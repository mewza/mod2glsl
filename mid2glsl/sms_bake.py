#!/usr/bin/env python3
"""sms_bake.py — SMS-style piano bake for mid2glsl (--sms).

Per-zone additive resynthesis: split the keyboard into <=13 anchor zones, and
for each zone MEASURE per-partial amplitude envelopes from a real piano sample
(FluidR3 grand by default) as low-resolution control curves. The GLSL voice
plays sines steered by those curves; hammer/HF stays procedural (piano-man's
thwack). Storage = curves only, no PCM — the trade the ShaderToy "13 areas"
piano proved out, done by DIRECT analysis (STFT peak tracking) instead of a
blind GPU search: deterministic, seconds per key.

Stage-1 CLI (this file run directly): analyze + numpy resynth A/B metrics.
Stage-2 (bake_sms(), used by mid2glsl.py --sms): emit the const-data blob +
GLSL voice block that replaces //__PIANOMAN__.
"""
import math
import os, struct, sys, json
import numpy as np
from sf2_bake import parse_sf2

ENV_RATE   = 12.0     # control-curve rate, Hz ("low resolution" is the point)
DB_FLOOR   = -84.0    # quantizer floor (0..255 over 84 dB = 0.33 dB steps)
END_DB     = -72.0    # trim the curve once every partial is below this
MAX_ZONES  = 13
MAX_PART   = 28       # partial cap (low keys); high keys limited by Nyquist


# ── zone selection ──────────────────────────────────────────────────────────
def pick_anchor_zones(sf, bank=0, prog=0, vel=100, max_zones=MAX_ZONES):
    """Merge the font's key-split zones into <=max_zones anchors covering the
    piano range. Returns [{lo,hi,info}] sorted by key (info = cooked zone)."""
    zi = sf['zone_info']
    infos = [zi(z) for z in sf['presets'][(bank, prog)]]
    infos = [i for i in infos if i['vlo'] <= vel <= i['vhi']]
    # dedup stereo twins (prefer non-right channel), one info per key span
    seen, uniq = set(), []
    for i in sorted(infos, key=lambda i: (i['lo'], i['stype'] == 2)):
        span = (i['lo'], i['hi'])
        if span in seen: continue
        seen.add(span); uniq.append(dict(i))
    uniq = [i for i in uniq if i['hi'] >= 21 and i['lo'] <= 108]
    while len(uniq) > max_zones:                       # merge narrowest neighbours
        spans = [uniq[j]['hi'] - uniq[j]['lo'] + uniq[j+1]['hi'] - uniq[j+1]['lo']
                 for j in range(len(uniq) - 1)]
        j = int(np.argmin(spans))
        a, b = uniq[j], uniq[j+1]
        keep = dict(a if (a['hi']-a['lo']) >= (b['hi']-b['lo']) else b)
        keep['lo'] = a['lo']; keep['hi'] = b['hi']
        uniq[j:j+2] = [keep]
    return [{'lo': i['lo'], 'hi': i['hi'], 'info': i} for i in uniq]


def zone_pcm_stereo(sf, info):
    """(L, R, rate) — Salamander zones are stereo pairs (samp + linked samp2);
    mono fonts return L twice."""
    sm = sf['smpl']
    def rd(sm_, s_):
        n = s_['end'] - s_['start']
        return np.frombuffer(sm_[s_['start']*2:(s_['start']+n)*2], dtype='<i2').astype(np.float32) / 32768.0
    L = rd(sm, info['samp'])
    R = rd(sm, info['samp2']) if info.get('samp2') else L
    n = min(len(L), len(R))
    return L[:n], R[:n], float(info['samp']['rate'])


def zone_pcm_mono(sf, info):
    """Full natural-decay take for the zone's sample, mono float32 + rate."""
    s = info['samp']; sm = sf['smpl']
    n = s['end'] - s['start']
    raw = np.frombuffer(sm[s['start']*2:(s['start']+n)*2], dtype='<i2')
    return raw.astype(np.float32) / 32768.0, float(s['rate'])



# ── analysis ────────────────────────────────────────────────────────────────
def _stft_mag(x, rate, win=4096, hop=None):
    hop = hop or int(round(rate / 60.0))               # ~60 analysis frames/s
    if len(x) < win + hop:                             # tiny looped ROM waves (SC-55
        x = np.tile(x, int(np.ceil((win + 2 * hop) / max(len(x), 1))))  # class): tile = loop
    w = np.hanning(win).astype(np.float32)
    nfr = max(1, (len(x) - win) // hop)
    M = np.empty((nfr, win // 2 + 1), np.float32)
    for i in range(nfr):
        M[i] = np.abs(np.fft.rfft(x[i*hop:i*hop+win] * w))
    return M, hop, win


def _peak_mag(M, binf):
    """Peak-FOLLOWING partial tracker: search ±3 bins around the current peak each
    frame and let the window drift with it. A fixed predicted bin loses partials
    whose true frequency drifts (B-fit error grows with harmonic number) — the
    tracker then reads noise floor and fakes a crash-decay (the plucky-then-flat
    envelope, user 2026-09-04)."""
    n, nb = M.shape
    out = np.zeros(n, np.float32)
    b = int(round(binf))
    if b < 4 or b > nb - 5: return out
    for i in range(n):
        lo = max(1, b - 3); hi = min(nb - 2, b + 3)
        seg = M[i, lo:hi+1]
        j = int(np.argmax(seg))
        out[i] = seg[j]
        bn = lo + j
        if abs(bn - b) <= 2: b = bn                       # follow slow drift, ignore jumps
    return out


def fit_inharmonicity(M, rate, win, f0, n=18):
    """Piano inharmonicity B by WEIGHTED LEAST SQUARES on measured partial peaks:
    (f_k/(k f1))^2 - 1 = B k^2. Replaces the old magnitude-sum search, which had
    no prior and ran away to its own 1.5e-3 cap on treble zones (partial 16 landed
    ~3 semitones sharp = bell/"sitar" overtones — user 2026-09-04). Peaks are
    parabolically refined, outliers rejected, and B bounded to a per-register
    physical range."""
    fr0 = min(M.shape[0], 40)
    Ms = M[:fr0].mean(axis=0)
    binw = rate / win
    def peak(fc, tol):
        lo = int(max(1, (fc * (1 - tol)) / binw)); hi = int(min(len(Ms) - 2, (fc * (1 + tol)) / binw))
        if hi <= lo + 1: return None, 0.0
        seg = Ms[lo:hi + 1]; b = lo + int(np.argmax(seg))
        off = 0.0
        if 1 <= b < len(Ms) - 1:
            a, c, d = float(Ms[b-1]), float(Ms[b]), float(Ms[b+1])
            den = a - 2.0 * c + d
            if abs(den) > 1e-12: off = max(-1.0, min(1.0, 0.5 * (a - d) / den))
        return (b + off) * binw, float(Ms[b])
    f1, m1 = peak(f0, 0.03)                       # refine the root from its own peak
    if f1 is None or m1 <= 0.0: return 0.0
    ks, ys, ws = [], [], []
    for k in range(2, n + 1):
        fe = k * f1
        if fe * win / rate >= len(Ms) - 2: break
        fk, mk = peak(fe, 0.02 + 0.0015 * k)     # window widens with k (stretch grows)
        if fk is None or mk < 0.02 * m1: continue # too weak = unreliable
        y = (fk / (k * f1)) ** 2 - 1.0
        if y < -0.002 or y > 0.05: continue       # jumped to a wrong peak
        ks.append(k); ys.append(y); ws.append(mk)
    if len(ks) < 3: return 0.0
    ks = np.array(ks, float); ys = np.array(ys); ws = np.sqrt(np.array(ws))
    k2 = ks ** 2
    B = float(np.sum(ws * ys * k2) / max(np.sum(ws * k2 * k2), 1e-12))
    bmax = min(1.2e-3, max(3e-5, 2.5e-4 * (f0 / 440.0) + 6e-5))   # physical ceiling per register
    return float(np.clip(B, 0.0, bmax))


LOG_T0   = 0.0015     # log-time axis: t_i = T0*(2^(i/K)-1), i=0..11 (1.5 ms → ~6 s)
LOG_K    = 0.91926
LOG_N    = 12
def log_times():
    return np.array([LOG_T0 * (2.0 ** (i / LOG_K) - 1.0) for i in range(LOG_N)])


def analyze_zone(pcm, rate, f0):
    """-> dict(B, nP, env_rate, frames, env_db[nP][frames], dur)"""
    nyq_p = int((0.42 * rate) / f0)
    nP = int(min(MAX_PART, max(4, min(nyq_p, 15000.0 / f0))))
    cap = 7.0 if f0 < 200 else (5.0 if f0 < 800 else 3.5)   # longer tails (user: 'I like longer ones')
    pcm = pcm[:int(cap * rate) + 8192]
    M, hop, win = _stft_mag(pcm, rate)
    B = fit_inharmonicity(M, rate, win, f0)
    env = np.zeros((nP, M.shape[0]), np.float32)
    for k in range(1, nP + 1):
        fk = k * f0 * math.sqrt(1.0 + B * k * k)
        if fk > 0.47 * rate: env = env[:k-1]; nP = k - 1; break
        env[k-1] = _peak_mag(M, fk * win / rate)
    ref = max(env.max(), 1e-9)
    # MEASURED ONSET PHASES (stored in the old detune slot): phase of each partial's
    # bin over the first window, back-rotated to t=0 — the reference's coherent-attack
    # trick, done by measurement. (Detune itself stays dead: doublet peaks = saloon.)
    det_cents = np.zeros(nP, np.float32)          # now holds phase/2π in 0..1
    wd = 4096
    if len(pcm) >= wd:
        sp = np.fft.rfft(pcm[:wd] * np.hanning(wd))
        tc = (wd / 2.0) / rate
        for kk in range(1, nP + 1):
            fmod = kk * f0 * math.sqrt(1.0 + B * kk * kk)
            bi = int(round(fmod * wd / rate))
            if 1 <= bi < len(sp) - 1:
                ph = float(np.angle(sp[bi])) - 2.0 * math.pi * fmod * tc
                det_cents[kk-1] = (ph / (2.0 * math.pi)) % 1.0
    env_db = 20.0 * np.log10(np.maximum(env / ref, 10 ** (DB_FLOOR / 20.0)))
    # trim once everything has decayed
    alive = (env_db > END_DB).any(axis=0)
    last = int(np.argmax(~alive)) if (~alive).any() and not alive.all() else env_db.shape[1]
    last = max(last, int(0.5 * 60))                    # >= 0.5 s
    env_db = env_db[:, :last]
    # 12 Hz LINEAR RMS pooling (v1 engine — proven ±1 dB vs the takes; the sparse
    # log-cell axis SWOOPED audibly between cells: "abrupt / staccato / worse").
    frame_s = hop / rate
    pool = max(1, int(round(1.0 / (ENV_RATE * frame_s))))
    nfr = max(2, env_db.shape[1] // pool)
    need = nfr * pool
    if env_db.shape[1] < need:
        # ultra-short ROM samples (SC-55 class fonts) have fewer STFT frames than
        # one pooling window — extend with the last frame (they're looped tones)
        env_db = np.concatenate(
            [env_db, np.repeat(env_db[:, -1:], need - env_db.shape[1], axis=1)], axis=1)
    lin = 10.0 ** (env_db[:, :need] / 10.0)
    env_lo = 10.0 * np.log10(np.maximum(lin.reshape(nP, nfr, pool).mean(axis=2), 10 ** (DB_FLOOR / 10.0)))
    return {'B': float(B), 'nP': nP, 'env_rate': 1.0 / (pool * frame_s), 'det': det_cents,
            'env_db': env_lo, 'dur': nfr * pool * frame_s, 'ref': float(ref)}


def refine_zone(z, pcm, rate, f0, iters=2, clip_db=9.0):
    """CLOSE THE LOOP (user 2026-09-04): synthesize the model from its own curves,
    re-measure the synthesis through the IDENTICAL analysis pipeline, and correct
    the curves by the difference. A single measurement pass bakes in systematic
    bias (window leakage between partials, pooling smear, trim effects); iterating
    analysis->synthesis->analysis cancels it — the cheap version of the reference
    shader's GPU-search fit."""
    for _ in range(iters):
        n = int(z['dur'] * rate)
        t = np.arange(n, dtype=np.float64) / rate
        er = z['env_rate']; q = z['env_db']; nfr = q.shape[1]
        u = np.minimum(t * er, nfr - 1.001)
        i0 = u.astype(int); w = u - i0; w = w * w * (3 - 2 * w)
        synth = np.zeros(n, np.float64)
        for k in range(1, z['nP'] + 1):
            fk = k * f0 * math.sqrt(1.0 + z['B'] * k * k)
            if fk > 0.47 * rate: break
            db = q[k-1, i0] * (1 - w) + q[k-1, np.minimum(i0 + 1, nfr - 1)] * w
            synth += 10 ** (db / 20.0) * np.sin(2 * math.pi * fk * t + 0.37 * k)
        zs = analyze_zone(synth.astype(np.float32), rate, f0)
        m = min(nfr, zs['env_db'].shape[1]); kP = min(z['nP'], zs['nP'])
        # both curve sets are peak-normalized by their own analysis pass, so the
        # deltas carry per-partial/per-frame bias; absolute level is calibration's job
        delta = np.clip(z['env_db'][:kP, :m] - zs['env_db'][:kP, :m], -clip_db, clip_db)
        z['env_db'][:kP, :m] = z['env_db'][:kP, :m] + delta
    # renormalize so the loudest cell sits at 0 dB again — corrections above 0
    # would saturate the 8-bit quantizer ceiling and be lost
    z['env_db'] = np.clip(z['env_db'] - max(float(z['env_db'].max()), 0.0), DB_FLOOR, 0.0)
    return z


def lowrank_smooth(env_db, rank=None):
    """REFERENCE-SHADER TRICK (the pasted '13 areas' piano, rank-14 factorization):
    all partials share a small SMOOTH basis. Our raw per-partial STFT curves carry
    independent measurement jitter, so partials shimmer against each other on
    sustain -> the additive "sitar" buzz. A rank-R SVD of the [nP x nFr] dB matrix
    (+ 3-frame temporal smoothing of the basis) makes the partials coherent."""
    E = np.asarray(env_db, np.float64)
    nP, nF = E.shape
    if nP < 3 or nF < 4:
        return env_db
    r = rank or int(os.environ.get('SMS_RANK', '5'))
    r = max(1, min(r, nP, nF))
    U, S, Vt = np.linalg.svd(E, full_matrices=False)
    # smooth the time-basis vectors (3-frame moving average, edge-safe)
    Vs = Vt[:r].copy()
    if nF >= 3:
        Vs[:, 1:-1] = (Vt[:r, :-2] + Vt[:r, 1:-1] + Vt[:r, 2:]) / 3.0
    R = (U[:, :r] * S[:r]) @ Vs
    return np.clip(R, DB_FLOOR, 0.0).astype(np.float32)


def quantize(env_db):
    q = np.clip(np.round((env_db - DB_FLOOR) / (-DB_FLOOR) * 255.0), 0, 255)
    return q.astype(np.uint8)


# ── SMS-LOOP: real seamless stereo loop for the SUSTAIN (kills the additive
# inter-partial "sitar" ripple — user 2026-09-04). Stored as MID (L+R)/2 +
# SIDE (L-R) mid/side arrays, both 8-bit, cubic-interpolated at playback. Ported
# from extract_salamander.py's register-aware seam finder. ────────────────────
def extract_loop_ms(L, R, rate, f0):
    """-> dict(mid u8[], side u8[], loopLen, rate, dec, sideGain) or None.
    A seamless single-period (bass/mid) or ~30ms multi-period (treble) loop taken
    from the steady region, both stereo channels phase-matched at the seam."""
    n = min(len(L), len(R))
    if n < int(0.35 * rate) + 8:
        return None
    L = L[:n].astype(np.float64); R = R[:n].astype(np.float64)
    mono = 0.5 * (L + R)
    per = rate / max(f0, 20.0)
    dur = n / rate
    dec = float(np.clip(1.3 * (f0 / 262.0) ** 0.5, 0.60, 4.0))   # ring-down (physical)
    # loop start: a rising zero-crossing in the steady region, >=0.28s in
    loopStart = min(n - int(3 * per) - 4, int((dur - 0.05) * rate))
    loopStart = max(loopStart, int(0.28 * rate))
    for d in range(0, int(per) + 1):
        if loopStart + d + 1 < n and mono[loopStart + d] <= 0.0 < mono[loopStart + d + 1]:
            loopStart += d; break
    single = (per > 80.0)                                        # bass/mid: 1 period; treble: ~30ms
    nper = 1 if single else max(6, int(round(0.030 * rate / per)))
    targetLL = int(round(nper * per))
    if loopStart + targetLL + 4 >= n:
        targetLL = n - loopStart - 5
    if targetLL < 8:
        return None
    W = int(round(min(2.0 * per, 0.7 * targetLL))); search = int(round(0.5 * per))
    def _corr(ch, ll):
        if loopStart - W < 0 or loopStart + ll > n: return -2.0
        a = ch[loopStart - W:loopStart]; a = a - a.mean()
        b = ch[loopStart + ll - W:loopStart + ll]; b = b - b.mean()
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
    bestLL, bestSc = targetLL, -2.0
    for ll in range(max(8, targetLL - search), targetLL + search + 1):
        sc = min(_corr(L, ll), _corr(R, ll))
        if sc > bestSc: bestSc, bestLL = sc, ll
    loopLen = bestLL
    lo, hi = loopStart, loopStart + loopLen
    Lz = L[lo:hi].copy(); Rz = R[lo:hi].copy()
    # equal-power seam crossfade (~half a period) so the wrap has no step
    xf = int(min(0.5 * per, loopLen // 3, loopStart))
    if xf > 8:
        jj = np.arange(xf); wout = np.cos(0.5 * np.pi * jj / xf); win = np.sin(0.5 * np.pi * jj / xf)
        for ch, full in ((Lz, L), (Rz, R)):
            se = full[hi - xf:hi].copy(); sp = full[lo - xf:lo].copy()
            ch[loopLen - xf:loopLen] = se * wout + sp * win
    mid = 0.5 * (Lz + Rz); side = (Lz - Rz)
    pk = max(np.abs(mid).max(), 1e-6)
    mid_n = mid / pk                                             # mid normalized to [-1,1]
    sg = max(np.abs(side).max(), 1e-6)
    side_n = side / sg                                           # side normalized; sideGain restores it
    to8 = lambda x: np.clip(np.round(x * 127.0 + 128.0), 0, 255).astype(np.uint8)
    return dict(mid=to8(mid_n).tobytes(), side=to8(side_n).tobytes(),
                loopLen=loopLen, rate=float(rate), dec=dec, sideGain=float(sg / pk))


# ── numpy resynth (verification twin of the GLSL voice) ────────────────────
def resynth(z, f0, rate, dur=None):
    dur = dur or z['dur']
    n = int(dur * rate)
    t = np.arange(n, dtype=np.float64) / rate
    out = np.zeros(n, np.float64)
    q = quantize(z['env_db']).astype(np.float64) / 255.0 * (-DB_FLOOR) + DB_FLOOR
    er = z['env_rate']; nfr = q.shape[1]
    u = np.minimum(t * er, nfr - 1.001)
    i0 = u.astype(int); w = u - i0; w = w * w * (3 - 2 * w)
    det = z.get('det', np.zeros(z['nP']))
    rng = np.random.default_rng(7)
    for k in range(1, z['nP'] + 1):
        fk = k * f0 * math.sqrt(1.0 + z['B'] * k * k) * 2.0 ** (det[k-1] / 1200.0)
        if fk > 0.47 * rate: break
        db = q[k-1, i0] * (1 - w) + q[k-1, np.minimum(i0 + 1, nfr - 1)] * w
        out += 10 ** (db / 20.0) * np.sin(2 * math.pi * fk * t + rng.uniform(0, 6.28))
    m = np.abs(out).max()
    return (out / m if m > 0 else out).astype(np.float32)


def band_profile(x, rate, edges=(200, 800, 2500, 6000)):
    X = np.abs(np.fft.rfft(x * np.hanning(len(x))))**2
    f = np.fft.rfftfreq(len(x), 1.0 / rate)
    bands = []
    lo = 0.0
    for e in list(edges) + [rate / 2]:
        bands.append(X[(f >= lo) & (f < e)].sum()); lo = e
    b = np.array(bands); b = b / max(b.sum(), 1e-12)
    cent = float((f * X).sum() / max(X.sum(), 1e-12))
    return b, cent


# ── stage-1 CLI ─────────────────────────────────────────────────────────────
def main():
    sf_path = sys.argv[1] if len(sys.argv) > 1 else 'FluidR3_GM.sf2'
    sf = parse_sf2(sf_path)
    anchors = pick_anchor_zones(sf)
    print(f"{len(anchors)} anchor zones from {sf_path}:")
    total_bytes = 0
    report = []
    for a in anchors:
        f0 = a['info']['rootHz']
        pcm, rate = zone_pcm_mono(sf, a['info'])
        an = analyze_zone(pcm, rate, f0)
        qb = quantize(an['env_db'])
        total_bytes += qb.size + 8
        # A/B on the analysis window
        n = int(min(an['dur'], len(pcm) / rate) * rate)
        borig, corig = band_profile(pcm[:n], rate)
        bsyn,  csyn  = band_profile(resynth(an, f0, rate)[:n], rate)
        err = float(np.abs(borig - bsyn).sum())
        report.append((a, an, qb))
        print(f"  key {a['lo']:3d}-{a['hi']:3d}  f0 {f0:7.1f}Hz  B {an['B']:.2e}  "
              f"nP {an['nP']:2d}  {an['dur']:4.1f}s @{an['env_rate']:4.1f}Hz  "
              f"{qb.size:5d}B  bandΔ {err:.3f}  cent {corig:5.0f}/{csyn:5.0f}Hz")
    print(f"TOTAL curve data: {total_bytes} bytes = {total_bytes/16:.0f} uvec4")
    np.savez('sms_zones.npz', zones=np.array(
        [{'lo': a['lo'], 'hi': a['hi'], 'f0': a['info']['rootHz'],
          'B': an['B'], 'nP': an['nP'], 'env_rate': an['env_rate'],
          'q': quantize(an['env_db'])} for a, an, _ in report], dtype=object),
        allow_pickle=True)
    print("saved sms_zones.npz")


if __name__ == '__main__':
    main()



def _rms(x): return float(np.sqrt(np.mean(np.asarray(x, np.float64)**2)) + 1e-12)


def _write_cal_midi(path, keys, gap_ticks=1920, dur_ticks=1920):
    """One track, 120 bpm: each key vel-100 for dur, then a gap (480 tpq)."""
    ev = bytearray()
    def vlq(n):
        out = [n & 0x7F]; n >>= 7
        while n: out.append(0x80 | (n & 0x7F)); n >>= 7
        return bytes(reversed(out))
    ev += vlq(0) + bytes([0xC0, 0])                       # program 0
    for k in keys:
        ev += vlq(0) + bytes([0x90, k, 100])
        ev += vlq(dur_ticks) + bytes([0x80, k, 0])
        ev += vlq(gap_ticks) + bytes([0xB0, 123, 0])      # spacer (all notes off)
    ev += vlq(0) + bytes([0xFF, 0x2F, 0])
    trk = b'MTrk' + struct.pack('>I', len(ev)) + bytes(ev)
    hdr = b'MThd' + struct.pack('>IHHH', 6, 0, 1, 480)
    open(path, 'wb').write(hdr + trk)


def _calibrate_gains(sf_path, anchors, zA, zB, blob, cache='sms_calib.json'):
    import os, subprocess, wave, hashlib, json as _json
    keys = [max(a['lo'], min(a['hi'], (a['lo'] + a['hi']) // 2)) for a in anchors]
    tag = hashlib.md5((os.path.basename(sf_path) + repr(keys)).encode()).hexdigest()[:10]
    if os.path.exists(cache):
        c = _json.load(open(cache))
        if c.get('tag') == tag: return c['gains']
    _write_cal_midi('_sms_cal.mid', keys)
    subprocess.run(['fluidsynth', '-ni', '-F', '_sms_cal.wav', '-r', '44100', '-g', '0.6',
                    sf_path, '_sms_cal.mid'], capture_output=True)
    with wave.open('_sms_cal.wav') as w:
        n = w.getnframes(); ch = w.getnchannels()
        ref = np.frombuffer(w.readframes(n), '<i2').astype(np.float32) / 32768.0
        ref = ref.reshape(-1, ch).mean(axis=1)
    SRr = 44100; slot = 4.0                                # 2 s note + 2 s gap at 120 bpm
    gains = []
    for zi, (a, key) in enumerate(zip(anchors, keys)):
        seg = ref[int(zi * slot * SRr):int((zi * slot + 2.0) * SRr)]
        r_ref = _rms(seg)
        f0z, B, nP, nFr = zA[zi]
        z = {'B': B, 'nP': int(nP), 'env_rate': zB[zi][2], 'dur': nFr / max(zB[zi][2], 1.0),
             'env_db': np.frombuffer(bytes(blob[zB[zi][0]:zB[zi][0] + int(nP) * int(nFr)]),
                                     np.uint8).reshape(int(nP), int(nFr)).astype(np.float32)
                        / 255.0 * (-DB_FLOOR) + DB_FLOOR}
        f_play = 440.0 * 2.0 ** ((key - 69) / 12.0)
        y = resynth(z, f_play, SRr, dur=min(2.0, z['dur'])) * 0.62
        gains.append(max(-24.0, min(9.0, 20.0 * math.log10(max(r_ref, 1e-9) / max(_rms(y), 1e-9)))))
    m = max(gains)
    gains = [g - m for g in gains]                         # loudest zone = 0 dB (master 0.62 keeps scale)
    _json.dump({'tag': tag, 'gains': gains}, open(cache, 'w'))
    return gains

# ── stage-2: GLSL emission (mid2glsl --inst sms) ────────────────────────────
def _pack_u32(bts):
    """bytes -> little-endian u32 list, padded to a multiple of 4 words."""
    b = bytearray(bts)
    while len(b) % 16: b.append(0)
    return [b[i] | (b[i+1] << 8) | (b[i+2] << 16) | (b[i+3] << 24)
            for i in range(0, len(b), 4)]


def bake_sms(sf_path, key_lo=21, key_hi=108, base_vel=100):
    """mid2glsl --sms entry. v2 = sms_life (the 'life24' complex-knot architecture,
    user 2026-09-04: "this sounded really good"); SMS_V1=1 keeps the 12 Hz dB-curve
    engine below."""
    if os.environ.get('SMS_V1') == '1':
        return bake_sms_v1(sf_path, key_lo, key_hi)
    import sms_life
    return sms_life.bake_sms_life(sf_path, key_lo, key_hi, base_vel=base_vel)


def bake_sms_v1(sf_path, key_lo=21, key_hi=108):
    """Analyze sf_path's grand and emit the GLSL SMS voice block (everything
    from newPiano onward — caller keeps the piano-man preamble helpers).
    Zones outside [key_lo,key_hi] are pruned (compile time). Returns
    (glsl_text, n_uvec4)."""
    sf = parse_sf2(sf_path)
    anchors = pick_anchor_zones(sf)
    anchors = [a for a in anchors if a['hi'] >= key_lo and a['lo'] <= key_hi] or anchors
    # soft-layer infos for the same key spans (velocity-layer MORPH targets)
    zi_all = [sf['zone_info'](z) for z in sf['presets'][(0, 0)]]
    soft_of = lambda key: next((i for i in zi_all if i['lo'] <= key <= i['hi']
                                and i['vlo'] <= 36 <= i['vhi']), None)
    blob = bytearray(); zA = []; zB = []; refs = []; zL = []; zMO = []
    for a in anchors:
        f0 = a['info']['rootHz']
        pcm, rate = zone_pcm_mono(sf, a['info'])
        an = analyze_zone(pcm, rate, f0)
        if os.environ.get('SMS_REFIT') == '1':   # OFF by default: refit adds metallic 2.5-6kHz twang (user)
            an = refine_zone(an, pcm, rate, f0)          # closed-loop curve fit
        if os.environ.get('SMS_RANK', '5') != '0':       # reference-style low-rank coherent envelopes
            an['env_db'] = lowrank_smooth(an['env_db'])
        q = quantize(an['env_db'])                       # [nP][nFr] row-major
        zA.append((f0, an['B'], an['nP'], q.shape[1]))
        zB.append([len(blob), a['lo'], an['env_rate']])
        refs.append(an['ref'] * an['ref'] * an['nP'])    # ~zone energy (peak² × partial count)
        blob += q.tobytes()
        blob_det_mark = len(blob)
        # measured soft-vs-loud per-partial tilt (dB), SHAPE only (partial-1
        # anchored to 0 — absolute level lives in the γ velocity law). The old
        # blanket (1-v)·4.2·(pk-1) tilt guessed the shape — and for bass zones
        # guessed it backwards (soft bass concentrates in partials 2-5, not the
        # fundamental). 28 bytes/zone, straight from the font's own layers.
        tilt = np.zeros(an['nP'], np.float32)
        sz = soft_of(max(a['lo'], min(a['hi'], (a['lo'] + a['hi']) // 2)))
        if sz is not None:
            spcm, srate = zone_pcm_mono(sf, sz)
            sa = analyze_zone(spcm, srate, sz['rootHz'])
            m = min(an['nP'], sa['nP'])
            fr = min(6, an['env_db'].shape[1], sa['env_db'].shape[1])
            loud = an['env_db'][:m, :fr].mean(axis=1)
            soft = sa['env_db'][:m, :fr].mean(axis=1)
            tl = soft - loud
            tilt[:m] = tl - float(tl.mean())   # mean-anchored: keeps "soft bass fundamental drops MORE" (partial-1 anchoring erased it)
            if m < an['nP']: tilt[m:] = tilt[m-1] if m > 0 else 0.0
        blob += bytes(int(max(0, min(255, round((t + 24.0) * 8.0)))) for t in tilt)
        blob += bytes(int(max(0, min(255, round(dc * 255.0)))) for dc in an['det'])   # per-partial ONSET PHASE (φ/2π)
        # measured PER-PARTIAL STEREO BALANCE from Salamander's own L/R mics — the
        # reference shader's best stereo trick, done by measurement (user 2026-09-04).
        bal = np.zeros(an['nP'], np.float32)
        Lp, Rp, srate = zone_pcm_stereo(sf, a['info'])
        if Lp is not Rp:
            n1 = int(min(len(Lp), 1.2 * srate))
            ML, hopL, winL = _stft_mag(Lp[:n1], srate)
            MR, _, _ = _stft_mag(Rp[:n1], srate)
            for kk in range(1, an['nP'] + 1):
                fk = kk * f0 * math.sqrt(1.0 + an['B'] * kk * kk)
                bfr = fk * winL / srate
                aL = float(_peak_mag(ML, bfr).mean()); aR = float(_peak_mag(MR, bfr).mean())
                bal[kk-1] = max(-12.0, min(12.0, 20.0 * math.log10(max(aL, 1e-9) / max(aR, 1e-9))))
        blob += bytes(int(max(0, min(255, round(b8 * 10.0 + 127.0)))) for b8 in bal)
        # R-channel onset phases (L already in the det slot): each mic keeps its own
        # measured phase — the true stereo attack of the recording.
        phR = np.array(an['det'], np.float32).copy()
        if Lp is not Rp and len(Rp) >= 4096:
            spR = np.fft.rfft(Rp[:4096] * np.hanning(4096))
            tcR = 2048.0 / srate
            for kk in range(1, an['nP'] + 1):
                fmod = kk * f0 * math.sqrt(1.0 + an['B'] * kk * kk)
                bi = int(round(fmod * 4096.0 / srate))
                if 1 <= bi < len(spR) - 1:
                    phv = float(np.angle(spR[bi])) - 2.0 * math.pi * fmod * tcR
                    phR[kk-1] = (phv / (2.0 * math.pi)) % 1.0
        blob += bytes(int(max(0, min(255, round(x8 * 255.0)))) for x8 in phR)
        if os.environ.get('SMS_LOOP_BAKE') != '1':   # loop hybrid OFF by default: didn't
            zL.append((0, 0, float(rate), 3.0, 0.0)); zMO.append(0); continue  # cure the "synthetic"
        # ── MASTER amplitude envelope (per frame RMS of the full reconstruction),
        # max-normalized 8-bit: the LOOPED sustain follows this instead of summing
        # rippling partials. nFr bytes.
        nFr = an['env_db'].shape[1]
        lin = 10.0 ** (an['env_db'] / 10.0)                    # per-partial power
        mp_db = 10.0 * np.log10(np.maximum(lin.sum(axis=0), 10 ** (DB_FLOOR / 10.0)))
        mp_db = mp_db - float(mp_db.max())                     # peak = 0 dB
        zMO.append(len(blob))
        blob += quantize(mp_db[None, :]).tobytes()             # [1][nFr]
        # ── real seamless STEREO loop (mid + side) for the sustain
        Ll, Rl, lr = zone_pcm_stereo(sf, a['info'])
        lp = extract_loop_ms(Ll, Rl, lr, f0)
        if lp is None:                                         # fallback: no loop -> additive only
            zL.append((0, 0, float(rate), 3.0, 0.0))
        else:
            loopOff = len(blob)
            blob += lp['mid']; blob += lp['side']
            zL.append((loopOff, lp['loopLen'], lp['rate'], lp['dec'], lp['sideGain']))
    # per-zone GAIN calibrated against FLUIDSYNTH itself: render one note per
    # zone through the font (once, cached), measure RMS, and set the zone gain
    # to ref/ours. Sample-peak heuristics got this exactly backwards.
    gains = _calibrate_gains(sf_path, anchors, zA, zB, blob)
    for zb, g in zip(zB, gains): zb.append(g)
    # tail slope per zone (dB/s): beyond the stored curve the voice EXTRAPOLATES
    # this decay. Clamp-holding the last frame left duration-capped zones singing
    # their final level FOREVER under the pedal (the phase-coherent ~195 Hz smear
    # that dominated the band profile).
    zD = []
    for (off, lo, er, g), (f0, B, nP, nFr) in zip(zB, zA):
        fund = np.frombuffer(bytes(blob[off:off + nFr]), np.uint8).astype(np.float32) / 255.0 * (-DB_FLOOR) + DB_FLOOR
        i0 = max(1, int(nFr * 0.6))
        slope = (float(fund[-1]) - float(fund[i0])) / max((nFr - 1 - i0) / max(er, 1.0), 0.25)
        zD.append(min(-6.0, max(-60.0, slope)))
    words = _pack_u32(blob)
    nvec4 = len(words) // 4
    # shards <= 1024 uvec4 (ShaderToy const-array comfort zone)
    shards = [words[i:i+4096] for i in range(0, len(words), 4096)]
    g = [f"// ── SMS piano: measured partial-envelope curves from {sf_path.split('/')[-1]} ──",
         f"// {len(anchors)} zones, {len(blob)} curve bytes = {nvec4} uvec4; sines steered by 12 Hz 8-bit dB curves,",
         "// hammer/HF procedural. penguin/new/antiRes collapse to the ONE additive voice.",
         f"const int SMS_NZ = {len(anchors)};"]
    def fm(x):
        t = f"{x:.6g}"
        return t if ('.' in t or 'e' in t or 'E' in t) else t + ".0"   # GLSL ES: array/ctor args must be REAL floats ("12" breaks ShaderToy)
    g.append("const vec4 smsZA[SMS_NZ] = vec4[](" + ",".join(
        f"vec4({fm(f0)},{B:.3e},{nP}.,{nf}.)" for f0, B, nP, nf in zA) + ");")
    g.append("const float smsZD[SMS_NZ] = float[](" + ",".join(fm(d) for d in zD) + ");")
    g.append("const vec4 smsZB[SMS_NZ] = vec4[](" + ",".join(
        f"vec4({off}.,{lo}.,{fm(er)},{fm(gdb)})" for off, lo, er, gdb in zB) + ");")
    # SMS-LOOP tables: sustain loop (offset,len,nativeRate,ringDec), side gain, master-env offset
    g.append("const vec4 smsZL[SMS_NZ] = vec4[](" + ",".join(
        f"vec4({lo}.,{ll}.,{fm(sr)},{fm(dc)})" for lo, ll, sr, dc, sg in zL) + ");")
    g.append("const float smsLSG[SMS_NZ] = float[](" + ",".join(fm(sg) for *_, sg in zL) + ");")
    g.append("const float smsZMO[SMS_NZ] = float[](" + ",".join(fm(mo) for mo in zMO) + ");")
    for si, sh in enumerate(shards):
        rows = [f"uvec4({sh[i]}u,{sh[i+1]}u,{sh[i+2]}u,{sh[i+3]}u)" for i in range(0, len(sh), 4)]
        g.append(f"const uvec4 smsW{si}[{len(rows)}] = uvec4[](" + ",".join(rows) + ");")
    acc = ["float smsB(uint i){", "    uint j = i >> 4u;"]
    for si in range(len(shards)):
        n = len(shards[si]) // 4
        cond = "if (j < %du) " % sum(len(x)//4 for x in shards[:si+1]) if si < len(shards)-1 else ""
        base = sum(len(x)//4 for x in shards[:si])
        acc.append(f"    {cond}{{ uvec4 w = smsW{si}[j - {base}u]; return float((w[(i>>2u)&3u] >> (8u*(i&3u))) & 255u); }}")
    acc.append("}")
    g += acc
    g.append(r"""
#ifndef SMS_BODY
#define SMS_BODY 0.0   // reference body-mode layer (drones at 0.5f0/1.5f0 on held notes)
#endif
#ifndef SMS_HALF
#define SMS_HALF 0.0   // reference half-harmonic layer (octave-below drone = 'sitar')
#endif
#ifndef SMS_SHED
#define SMS_SHED 0.0    // sustain high-partial shed dB/(partial·s). OFF: it darkened the
                        // tone but did NOT fix the additive "sitar" (inter-partial beating
                        // is intrinsic to sparse additive — user 2026-09-04). opt-in only.
#endif
// smooth 1-D value noise (the pasted shader's x() — cubic, NOT stepped: steps dump LF)
float smsVN(float x, float sd)
{
    float i = floor(x), fq = x - i; fq = fq * fq * (3.0 - 2.0 * fq);
    float a0 = fract((i + 1.0) * 0.618034 + sd * 0.7548777) * 2.0 - 1.0;
    float b0 = fract((i + 2.0) * 0.618034 + sd * 0.7548777) * 2.0 - 1.0;
    return mix(a0, b0, fq);
}
vec2 smsZoneSum(float k, float f, float t, float s, float v, int z, int ZERO)
{
    vec4 A = smsZA[z], Bz = smsZB[z];
    float nFr = A.w;                                            // = 12 log-time cells
    // envelope time scales with TRANSPOSITION inside the zone (higher = faster decay)
    float te = t * clamp(f / A.x, 0.7, 1.45);
    float u = min(te * Bz.z, nFr - 1.001);                      // 12 Hz linear cells (v1 engine)
    float fi = floor(u), fw = u - fi;
    fw = fw * fw * (3.0 - 2.0 * fw);                            // C1 — kinked interp rings sidebands
    float tw = clamp((0.787 - v) * 2.31, 0.0, 1.15);            // velocity-layer morph weight
    float uni = mix(0.00038, 0.00018, smoothstep(36.0, 96.0, k));   // 2-string unison detune (beating sustain)
    vec2 sum2 = vec2(0.0);                                          // STEREO: unison taps cross-weighted L/R (reference trick)
    int nP = int(A.z);
    uint zoff = uint(Bz.x), tiltOff = zoff + uint(nP) * uint(nFr), detOff = tiltOff + uint(nP);
    uint balOff = detOff + uint(nP), phROff = balOff + uint(nP);
    for (int p = ZERO; p < 28; p++) {
        if (p >= nP) break;
        float pk = float(p + 1);
        float fk = pk * f * sqrt(1.0 + A.y * pk * pk);          // tuning from B only (measured detune = saloon)
        if (fk > 18500.0) break;
        uint off = zoff + uint(p) * uint(nFr) + uint(fi);
        float db = mix(smsB(off), smsB(off + 1u), fw) * 0.32941176 - 84.0 + Bz.w;
        db += smsZD[z] * max(te - (nFr - 1.0) / Bz.z, 0.0);     // past the curve: keep decaying
        db += tw * (smsB(tiltOff + uint(p)) * 0.125 - 24.0);    // measured soft-layer tilt
        // SUSTAIN HIGH-PARTIAL SHED (user 2026-09-04): a sparse additive bank's
        // inharmonic partials beat each other on held notes = metallic "sitar" +
        // over-bright. Real strings shed highs fast; roll partial p down the longer
        // it rings. Zero for short notes -> fur-elise staccato stays untouched.
        db -= clamp(te - 0.25, 0.0, 6.0) * float(p) * SMS_SHED;
        float ph  = smsB(detOff + uint(p)) * 0.02463994;        // MEASURED onset phase, L mic (byte·2π/255)
        float phR = smsB(phROff + uint(p)) * 0.02463994;        // …and the R mic's own phase (true stereo attack)
        float amp = exp2(db * 0.16609640474);
        // UNEQUAL unison taps (equal taps beat to full cancellation), CROSS-WEIGHTED
        // per channel like the reference: low tap leans L, high tap leans R — the
        // decorrelation that makes its sustain wide.
        // reference precision trick: phase = 2π·fract(i·fract(f) + (t−i)·f) — float32-safe
        float ti = floor(t);
        float f0t = fk * (1.0 - uni), f1t = fk * (1.0 + uni);
        float a0 = kTau * fract(ti * fract(f0t) + (t - ti) * f0t);
        float a1 = kTau * fract(ti * fract(f1t) + (t - ti) * f1t);
        float bal = (smsB(balOff + uint(p)) - 127.0) * 0.005;   // measured L/R balance, dB/20 → exp2 form
        float gL = exp2(bal * 3.32193 * 0.5), gR = exp2(-bal * 3.32193 * 0.5);
        sum2 += amp * vec2(gL * (0.72 * sin(a0 + ph)  + 0.38 * sin(a1 + ph  + 1.7)),
                           gR * (0.60 * sin(a0 + phR) + 0.50 * sin(a1 + phR + 1.7)));
    }
    return sum2;                    // stereo; damp is applied ONCE by the caller
}
// hammer (ported from the reference shader's e(): two smooth-noise streams + thump + knock),
// hardness driven by VELOCITY instead of its fixed 0.8
vec2 smsHammer(float k, float t, float v)
{
    if (t > 0.09) return vec2(0.0);
    float h = clamp(0.30 + 0.62 * v, 0.25, 0.92);
    float r = smoothstep(32.0, 100.0, k), f = note2freq(k);
    float c = mix(0.0065, 0.00175, h) * mix(1.22, 0.78, r);
    float e = exp(-t / max(c, 0.00025));
    float a = mix(2300.0, 6500.0, h) * mix(0.86, 1.1, r), b = min(11800.0, a * 1.72);
    float sd = k * 0.371 + 7.0;
    float d = 0.72 * smsVN(t * a, sd + 1.3) + 0.28 * smsVN(t * b, sd + 9.1);
    float g = 0.72 * smsVN((t + 7.3e-5) * a, sd + 4.7) + 0.28 * smsVN((t + 1.09e-4) * b, sd + 13.2);
    vec2 nz = mix(0.06, 0.185, h) * mix(0.82, 1.08, r) * e * vec2(d, g);
    float th = f * (1.0 + 0.00048 * h * exp(-112.0 * t)), o = exp(-t / mix(0.024, 0.014, h));
    vec2 thmp = (0.018 + 0.032 * h) * o * vec2(sin(kTau * th * t + 0.1) + 0.24 * sin(kTau * 2.01 * th * t + 0.31),
                                               sin(kTau * th * t + 0.13) + 0.24 * sin(kTau * 1.99 * th * t + 0.43));
    float qk = 1.0 - smoothstep(48.0, 72.0, k), uq = min(900.0, 3.15 * f);
    vec2 knock = 0.0144 * qk * exp(-t / 0.03) * vec2(sin(kTau * uq * t + 0.28), sin(kTau * uq * 1.008 * t + 0.52));
    return 0.72 * (nz + thmp) + knock;
}
// ATTACK BRIDGE — ported from the reference shader's f(): a physical 10-harmonic
// layer (3-string unison, strike-position comb, hammer lowpass) carrying the first
// ~450 ms, crossfaded out as the measured sines take over. Hardness follows velocity.
vec2 smsAttack(float k, float t, float v)
{
    if (t > 0.45) return vec2(0.0);
    float h = clamp(0.30 + 0.62 * v, 0.25, 0.92);
    float f = note2freq(k), r = smoothstep(36.0, 96.0, k);
    float aBl = smoothstep(43.5, 49.0, k), bBl = smoothstep(59.0, 64.5, k);
    float cW = 1.0 - aBl, dW = aBl * (1.0 - bBl), eW = bBl;
    float gW = 0.5 * dW + eW / 3.0, jW = cW + eW / 3.0;
    float l = mix(0.00038, 0.00018, r) * (0.86 + 0.14 * h);
    float m = clamp(6e-5 * pow(1.345, log2(max(f, 27.5) / 27.5)), 2.7e-5, 0.001);
    float o = (4e-4 + 0.00445 * clamp((80.0 - k) / 60.0, 0.0, 1.0)) * (1.0 - 0.35 * h);
    float sp = mix(0.118, 0.142, smoothstep(30.0, 104.0, k)) + 0.00066;
    float bnd = 1.0 + 0.00042 * h * exp(-108.0 * t);
    vec2 y = vec2(0.0);
    for (int i = 1; i <= 10; i++) {
        float n = float(i);
        float u = f * n * sqrt(1.0 + m * n * n) * bnd;
        if (u > 15500.0) break;
        float x = u * o;
        float q = 1.0 / (1.0 + x * x) * abs(sin(3.1415927 * n * sp)) / pow(n, 1.0272);
        q *= 1.0 + (0.18 + 0.4 * h) * exp(-t / 0.026) * (1.0 - inversesqrt(n));
        q *= exp(-t * (4.8 + 1.55 * n)) * (1.0 - exp(-t / max(0.38 * o + 1.8e-5 * n, 4.5e-5)))
           * exp(-max(0.0, t - 0.24) * mix(7.0 + 0.0015 * u, 0.16, 0.35));
        float ph = fract(n * 0.618034) * 0.5 + 0.1 * (hash12(vec2(k * 0.173 + 2.0, n)) - 0.5);
        float w0 = sin(kTau * u * (1.0 - l) * t + ph), w1 = sin(kTau * u * t + ph + 0.19),
              w2 = sin(kTau * u * (1.0 + l) * t + ph + 0.39);
        y += q * vec2(1.07 * gW * w0 + jW * w1 + 0.93 * gW * w2,
                      0.93 * gW * w0 + jW * w1 + 1.07 * gW * w2);
    }
    return y * (0.0756 * exp(-t / mix(0.23, 0.13, r)));
}
// BODY MODES — the reference's g(): 10 soundboard modes, random per-note gains,
// per-mode phase offset on the R channel (stereo decorrelation).
vec2 smsBody(float k, float t)
{
    if (t > 2.4) return vec2(0.0);
    float f = note2freq(k), r = smoothstep(32.0, 100.0, k);
    float a = 0.6921694 * mix(1.18, 0.7, r), bb = 1.0 - exp(-120.0 * t);
    float c = floor(k + 0.5);
    vec2 y = vec2(0.0);
    for (int i = 0; i < 10; i++) {
        vec4 m = bodyMode(i);
        float d = 0.22 + 0.78 * smoothstep(0.38 * f, 0.88 * f, m.x);
        float g = inversesqrt(1.0 + pow(m.x / max(5.5 * f, 260.0), 2.0));
        float j = 2.0 * fract((c + 1.0) * 0.618034 + (101.0 + 17.0 * float(i)) * 0.7548777) - 1.0;
        float l = (j < 0.0 ? -1.0 : 1.0) * (0.48 + 0.52 * abs(j));
        float e = a * bb * exp(-m.z * t) * d * g * l, w = kTau * m.x * t;
        y += m.y * e * vec2(sin(w), sin(w + m.w));
    }
    return 0.07 * y;
}
// HALF-HARMONICS — the reference's h(): 0.5f/1f/1.5f… soundboard singing, R at 1.00017x.
vec2 smsHalf2(float k, float t)
{
    if (t < 0.012) return vec2(0.0);
    float f = note2freq(k), r = clamp((k - 21.0) / 87.0, 0.0, 1.0);
    float a = 0.23988352 * (1.0 - exp(-8.0 * t));
    vec2 y = vec2(0.0);
    for (int i = 1; i <= 6; i++) {
        float q = 0.5 * float(i), b = f * q;
        if (b < 27.0 || b > 12000.0) continue;
        float e = a * exp(-t * (0.18 + 0.045 * q + 0.22 * r)) / (1.5 + q * q);
        float c = kTau * fract(float(i + 1) * 0.618034 + (floor(k) * 0.13 + 17.0) * 0.7548777);
        y += e * vec2(sin(kTau * b * t + c), sin(kTau * b * 1.00017 * t + c + 0.31));
    }
    return 0.055 * y;
}
#ifndef SMS_LOOP
#define SMS_LOOP 0     // 1 = real looped stereo sustain (kills additive "sitar"); 0 = pure additive
#endif
// REAL seamless stereo loop for the SUSTAIN: mid+side arrays cubic-interpolated at
// the pitch-shifted loop position, master-envelope amplitude, ring-down tail. The
// looped waveform is perfectly periodic -> no inter-partial beating (user 2026-09-04).
vec2 smsLoop(int z, float f, float t)
{
    vec4 L = smsZL[z];
    float loopLen = L.y;
    if (loopLen < 2.0) return vec2(-1e9);                       // no loop for this zone
    float loopOff = L.x, nrate = L.z;
    vec4 A = smsZA[z], Bz = smsZB[z];
    float nFr = A.w, er = Bz.z;
    // MASTER amplitude envelope (smooth, ripple-free), interpolated at t + tail
    float te = t * clamp(f / A.x, 0.7, 1.45);
    float mu = min(te * er, nFr - 1.001);
    float mfi = floor(mu), mfw = mu - mfi; mfw = mfw * mfw * (3.0 - 2.0 * mfw);
    uint mo = uint(smsZMO[z]);
    float mdb = mix(smsB(mo + uint(mfi)), smsB(mo + uint(min(mfi + 1.0, nFr - 1.0))), mfw)
              * 0.32941176 - 84.0;
    mdb += smsZD[z] * max(te - (nFr - 1.0) / er, 0.0);          // decay past the stored curve
    float amp = exp2(mdb * 0.16609640474);
    // loop playback position (pitch-shifted to this note), 4-tap Catmull-Rom
    float pos = mod(t * nrate * (f / A.x), loopLen);
    float ip = floor(pos), fr = pos - ip;
    uint moff = uint(loopOff), soff = uint(loopOff + loopLen);
    float sg = smsLSG[z];
    float mid = 0.0, side = 0.0;
    for (int j = -1; j <= 2; j++) {                            // Catmull-Rom weights
        float x = fr - float(j);
        float w = (abs(x) < 1.0) ? (1.5*abs(x)*abs(x)*abs(x) - 2.5*abs(x)*abs(x) + 1.0)
                : (abs(x) < 2.0) ? (-0.5*abs(x)*abs(x)*abs(x) + 2.5*abs(x)*abs(x) - 4.0*abs(x) + 2.0) : 0.0;
        float idx = mod(ip + float(j), loopLen);
        mid  += w * (smsB(moff + uint(idx)) * 0.00787402 - 1.00787);
        side += w * (smsB(soff + uint(idx)) * 0.00787402 - 1.00787);
    }
    side *= sg;
    return vec2(mid + 0.5 * side, mid - 0.5 * side) * amp;      // L=mid+side/2, R=mid-side/2
}
vec2 newPiano(float k, float t, float s, float v, int ZERO)
{
    int z = 0;
    for (int i = ZERO; i < SMS_NZ; i++) if (k >= smsZB[i].y) z = i;
    float nd = k - 66.0;
    float f  = note2freq(k + 0.00035 * nd * nd * nd / 100.0);   // stretch tuning (piano-man convention)
    vec2 sum;
    {   // ±0.35-semitone ZONE CROSSFADE at boundaries — no timbre step mid-run
        const float e = 0.35;
        float loB = smsZB[z].y;
        float hiB = (z + 1 < SMS_NZ) ? smsZB[z + 1].y : 1e5;
        if (z > 0 && k < loB + e) {
            float w = smoothstep(loB - e, loB + e, k);
            sum = mix(smsZoneSum(k, f, t, s, v, z - 1, ZERO), smsZoneSum(k, f, t, s, v, z, ZERO), w);
        } else if (z + 1 < SMS_NZ && k > hiB - e) {
            float w = smoothstep(hiB - e, hiB + e, k);
            sum = mix(smsZoneSum(k, f, t, s, v, z, ZERO), smsZoneSum(k, f, t, s, v, z + 1, ZERO), w);
        } else {
            sum = smsZoneSum(k, f, t, s, v, z, ZERO);
        }
    }
#if SMS_LOOP
    {   // crossfade the additive ATTACK into the real looped SUSTAIN (~0.3s): the
        // additive carries the transient, the loop the ripple-free steady tone.
        vec2 lp = smsLoop(z, f, t);
        if (lp.x > -1e8) {
            float w = smoothstep(0.18, 0.42, t);               // 0 attack -> 1 sustain
            sum = mix(sum, lp, w);
        }
    }
#endif
    // key-dependent damper: bass dampers leak (slow), trebles choke fast, and the
    // top octave has NO dampers on a real action — notes just ring out.
    float dr = (k > 88.0) ? 2.5 : mix(5.0, 14.0, smoothstep(35.0, 75.0, k));
    float damp = (t > s) ? exp(-(t - s) * dr) : 1.0;
    sum *= min(t * mix(160.0, 420.0, v), 1.0);                  // velocity-shaped attack (soft = slower rise)
    float g = 1.30 * pow(v, 2.7);                               // fluidsynth-measured velocity law
    vec2 y = sum * g * damp;
    // reference-parity layer mix: their layers sum at unity against a 0.6967 master —
    // ours is g (=0.68 at forte), so layers ride g/0.6967. No extra boosts, no sine duck.
    float lg = g * 1.435;
    // smsBody + smsHalf2 are the reference shader's OWN-piano colour layers: both put
    // energy at 0.5f0/1.5f0 (an octave-below + fifth DRONE) that decays ~10x slower
    // than the measured Salamander partials, so on held notes the drone takes over =
    // "sitar/tanpura". The real Salamander has NO such lines. OFF by default
    // (user 2026-09-04, measured: 0.5f0 -20 dB -> -104 dB with them off).
    y += (smsAttack(k, t, v) + smsHammer(k, t, v)
          + SMS_BODY * smsBody(k, t) + SMS_HALF * smsHalf2(k, t)) * lg * damp;
    float pan = clamp((k - 60.0) / 88.0, -0.35, 0.35);
    return vec2(y.x * (1.0 - pan), y.y * (1.0 + pan));
}
vec2 penguinPiano(float k, float t, float s, float v, int ZERO){ return newPiano(k, t, s, v, ZERO); }
vec2 antiResLayer(float k, float t, float s, float v, int ZERO){ return vec2(0.0); }
vec2 pianoStrings(float k, float t, float s, float v, int ZERO){ return newPiano(k, t, s, v, ZERO); }
""")
    return "\n".join(g) + "\n", nvec4


# ── GM-SMS: SMS-model the GM programs a song uses (user 2026-09-04) ─────────
def _gm_calibrate(sf_path, rows, base=0.032):
    """Per-zone gains: fluidsynth renders one mid-key note per zone (the balance
    truth), the numpy model renders the same note, gain = ref_rms/model_rms
    scaled to the GM engine's hand-voice loudness convention (~bassStab 0.02)."""
    import subprocess, wave, tempfile
    evs = []
    for r in rows:
        k = max(r['lo'], min(r['hi'], (r['lo'] + r['hi']) // 2))
        evs.append((r['prog'], k))
    # cal midi: prog change + 1.0s note + 0.6s gap each
    tr = bytearray(); tick = 0
    def vlq(n):
        out = [n & 0x7F]; n >>= 7
        while n: out.append(0x80 | (n & 0x7F)); n >>= 7
        return bytes(reversed(out))
    for pg, k in evs:
        tr += vlq(0) + bytes([0xC0, pg])
        tr += vlq(0) + bytes([0x90, k, 100])
        tr += vlq(480) + bytes([0x80, k, 64])
        tr += vlq(288) + bytes([0xB0, 123, 0])
    tr += vlq(0) + bytes([0xFF, 0x2F, 0x00])
    hdr = b"MThd" + (6).to_bytes(4, 'big') + (0).to_bytes(2, 'big') + (1).to_bytes(2, 'big') + (480).to_bytes(2, 'big')
    mid = hdr + b"MTrk" + len(tr).to_bytes(4, 'big') + bytes(tr)
    open('_gms_cal.mid', 'wb').write(mid)
    subprocess.run(['fluidsynth', '-ni', '-F', '_gms_cal.wav', '-r', '44100', '-g', '0.6',
                    sf_path, '_gms_cal.mid'], capture_output=True)
    try:
        with wave.open('_gms_cal.wav') as w:
            ch = w.getnchannels()
            ref = np.frombuffer(w.readframes(w.getnframes()), '<i2').astype(np.float32) / 32768.0
            ref = ref.reshape(-1, ch).mean(axis=1)
    except Exception:
        for r in rows: r['gain'] = base
        return
    # slot timing: 480+288 ticks at the DEFAULT 120bpm/480tpq = 0.5s note + 0.3s gap
    seg = int(0.40 * 44100); step = int(0.80 * 44100)
    raws = []
    for i, r in enumerate(rows):
        a = i * step + int(0.02 * 44100)
        piece = ref[a:a + seg] if a + seg <= len(ref) else np.zeros(seg, np.float32)
        ref_rms = _rms(piece)
        key = max(r['lo'], min(r['hi'], (r['lo'] + r['hi']) // 2))
        f_expect = 440.0 * 2.0 ** ((key - 69) / 12.0)
        # DATA-DRIVEN OCTAVE (user heard 'wrong octave?'): dominant peak of the
        # fluidsynth note vs the expected pitch, snapped to the nearest power of 2
        r['fmul'] = 1.0
        if ref_rms > 1e-4:
            X = np.abs(np.fft.rfft(piece * np.hanning(len(piece))))
            fr = np.fft.rfftfreq(len(piece), 1 / 44100.0)
            band = (fr > 30) & (fr < 2500)
            Xb = X.copy(); Xb[~band] = 0.0
            # fundamental = lowest peak within 18 dB of the max in-band peak
            pkv = Xb.max()
            cand = np.where(Xb > pkv * 0.125)[0]
            if len(cand):
                f_est = float(fr[cand[0]])
                if f_est > 20:
                    r['fmul'] = float(2.0 ** round(math.log2(f_est / f_expect)))
                    r['fmul'] = min(4.0, max(0.25, r['fmul']))
        f = f_expect * r['fmul']
        n = seg; t = np.arange(n) / 44100.0
        q = np.frombuffer(r['q'], np.uint8).astype(np.float64).reshape(r['nP'], r['nfr'])
        er = r['er']; u = np.minimum(t * er, r['nfr'] - 1.001)
        i0 = u.astype(int); wgt = u - i0; wgt = wgt * wgt * (3 - 2 * wgt)
        m = np.zeros(n)
        for k2 in range(1, r['nP'] + 1):
            fk = k2 * f * math.sqrt(1.0 + r['B'] * k2 * k2)
            if fk > 15500: break
            db = q[k2-1, i0] * (1 - wgt) + q[k2-1, np.minimum(i0 + 1, r['nfr'] - 1)] * wgt
            db = db * 0.3294118 - 84.0 - 0.55 * (k2 - 1)
            m += 10 ** (db / 20.0) * np.sin(2 * math.pi * fk * t)
        raws.append(ref_rms / max(_rms(m), 1e-6))
    med = float(np.median([x for x in raws if x > 0]) or 1.0)
    for r, raw in zip(rows, raws):
        r['gain'] = float(np.clip(base * raw / max(med, 1e-9), 0.004, 0.10))
    if os.environ.get('SMS_DEBUG') == '1':
        for r, raw in zip(rows, raws):
            print("    cal: prog %3d keys %d-%d  fmul %.2f  raw %.3f  gain %.4f" %
                  (r['prog'], r['lo'], r['hi'], r.get('fmul', 1.0), raw, r['gain']))

def bake_gm_sms(sf_path, raw_notes, max_zones=3, max_part=12, budget_vec4=420):
    """SMS curve-bake for each MELODIC GM program the song uses, from sf_path's
    own samples, with the closed-loop refit. Sustained (looped) tones hold their
    final curve cell while the key is down and release at the font's rate;
    decaying tones play through like the piano. Drums stay on the engine kit.
    Returns (glsl_text, n_vec4, report_lines); glsl_text='' if nothing baked."""
    from sf2_bake import _usage
    sf = parse_sf2(sf_path)
    use = _usage(raw_notes)
    progs = [p for p in sorted(use, key=lambda p: -use[p]['w']) if p < 128]
    zi = sf['zone_info']
    rows, rep, total_u4 = [], [], 0
    for pg in progs:
        if (0, pg) not in sf['presets']:
            rep.append(f"    gm-sms: prog {pg}: not in font -> synth"); continue
        infos = [zi(z) for z in sf['presets'][(0, pg)]]
        vl = [i for i in infos if i['vlo'] <= 100 <= i['vhi']] or infos
        used = sorted(use[pg]['keys'])
        lo_u, hi_u = used[0], used[-1]
        seen, uniq = set(), []
        for i in sorted(vl, key=lambda i: (i['lo'], i.get('stype') == 2)):
            sp = (i['lo'], i['hi'])
            if sp in seen or i['hi'] < lo_u or i['lo'] > hi_u: continue
            seen.add(sp); uniq.append(i)
        if not uniq:
            rep.append(f"    gm-sms: prog {pg}: no zones for keys {lo_u}-{hi_u} -> synth"); continue
        if len(uniq) > max_zones:
            wcov = lambda i: sum(w for k, w in use[pg]['keys'].items() if i['lo'] <= k <= i['hi'])
            uniq = sorted(sorted(uniq, key=wcov)[-max_zones:], key=lambda i: i['lo'])
        uniq[0] = dict(uniq[0], lo=min(uniq[0]['lo'], max(lo_u, uniq[0]['lo'] - 7)))   # gentle edge-extend
        uniq[-1] = dict(uniq[-1], hi=max(uniq[-1]['hi'], min(hi_u, uniq[-1]['hi'] + 7)))  # cap ±7 st: >that = aliasing
        prows = []
        for info in uniq:
            f0 = info['rootHz']
            pcm, rate = zone_pcm_mono(sf, info)
            # SUSTAIN comes from the SoundFont VOLUME ENVELOPE, not the loop flag:
            # SC-55 loops even piano/marimba/steel-drum, but their env sustain is
            # low + decay is short so they RING DOWN while held. sus level >=0.5 and
            # slow decay = a true hold (organ/strings/pad); else it decays. (user:
            # 'envelopes still off on mkintro' — all-looped was baking as hold.)
            sf_sus = float(info.get('sus', 1.0))          # 0..1 env sustain level
            sf_dec = float(info.get('decay', 99.0))       # seconds to sustain level
            sustained = (sf_sus >= 0.5 and sf_dec >= 1.2)
            sus = 1 if sustained else 0
            # a decaying looped tone: BAKE the env's decay-to-sustain into the curve
            # tail so the model rings down like the SC-55 does at playback
            cap = 1.4 if sustained else max(2.2, min(6.0, sf_dec * 2.2 + 1.0))
            an = analyze_zone(pcm[:int(cap * rate) + 8192], rate, f0)
            an['nP'] = int(min(an['nP'], max_part))
            an['env_db'] = an['env_db'][:an['nP']]
            if os.environ.get('SMS_REFIT') == '1':   # OFF by default: refit adds metallic 2.5-6kHz twang (user)
                an = refine_zone(an, pcm[:int(cap * rate) + 8192], rate, f0)
                an['env_db'] = an['env_db'][:an['nP']]
            # looped PCM holds flat, so overlay the font's amp-envelope decay curve
            # onto the measured partials for decaying tones (the missing ring-down)
            if not sustained:
                nf = an['env_db'].shape[1]
                tt = np.arange(nf) / an['env_rate']
                # tau from the font decay but held SHORT: percussive tones must die,
                # not linger at the sustain level (user: mkintro envelopes too long)
                tau = float(np.clip(sf_dec * 0.55, 0.22, 1.6))
                dcurve = -tt / tau * (-DB_FLOOR)          # straight to SILENCE
                an['env_db'] = np.clip(an['env_db'] + dcurve[None, :], DB_FLOOR, 0.0)
                # trim to where the whole zone has crossed END_DB (drop the dead tail)
                alive = (an['env_db'] > END_DB).any(axis=0)
                cut = int(np.argmax(~alive)) if (~alive).any() and not alive.all() else nf
                an['env_db'] = an['env_db'][:, :max(cut, int(0.25 * an['env_rate']))]
            nfr = int(min(an['env_db'].shape[1], 17 if sustained else 46))
            q = quantize(an['env_db'][:, :nfr])
            rel = 6.9 / max(min(float(info.get('release', 0.25) or 0.25), 4.0), 0.05)
            prows.append(dict(prog=pg, lo=info['lo'], hi=info['hi'], f0=f0, B=an['B'],
                              nP=an['nP'], nfr=nfr, sus=sus, rel=min(rel, 60.0),
                              er=an['env_rate'], q=q.tobytes()))
        u4 = sum((len(r['q']) + 15) // 16 for r in prows) + 3 * len(prows)
        if total_u4 + u4 > budget_vec4:
            rep.append(f"    gm-sms: prog {pg}: skipped (budget {total_u4}+{u4}>{budget_vec4}) -> synth"); continue
        total_u4 += u4
        rows += prows
        rep.append(f"    gm-sms: prog {pg}: {len(prows)} zone(s), {u4} vec4, "
                   f"{'sustained' if prows[0]['sus'] else 'decaying'}")
    if not rows:
        return "", 0, rep
    for r in rows: r['gain'] = 0.42   # first-cut level (the 0.088-bandDelta build)
    blob = bytearray(); tA = []; tB = []; tK = []
    for r in rows:
        off = len(blob)
        blob += r['q']
        tA.append("vec4(%.4f, %.7f, %d.0, %d.0)" % (r['f0'], r['B'], r['nP'], r['nfr']))
        tB.append("vec4(%d.0, %.4f, %d.0, %.3f)" % (off, r['er'], r['sus'], r['rel']))
        tK.append("vec4(%d.0, %d.0, %d.0, %.5f)" % (r['prog'], r['lo'], r['hi'], r.get('gain', 0.03)))
    words = _pack_u32(bytes(blob))
    n = len(rows)
    g = ["#define GMSMS 1",
         "const int GMS_N = %d;" % n,
         "const vec4 gmsZA[%d] = vec4[%d](%s);" % (n, n, ",".join(tA)),
         "const vec4 gmsZB[%d] = vec4[%d](%s);" % (n, n, ",".join(tB)),
         "const vec4 gmsZK[%d] = vec4[%d](%s);" % (n, n, ",".join(tK)),
         "const uvec4 gmsW0[%d] = uvec4[%d](%s);" % (len(words)//4, len(words)//4,
             ",".join("uvec4(%du,%du,%du,%du)" % tuple(words[i:i+4]) for i in range(0, len(words), 4))),
         "float gmsB(uint i){ uvec4 w = gmsW0[i >> 4u]; return float((w[(i>>2u)&3u] >> (8u*(i&3u))) & 255u); }",
         r"""int gmsZone(uint prog, float key){
    for (int z = 0; z < GMS_N; z++)
        if (uint(gmsZK[z].x) == prog && key >= gmsZK[z].y - 0.5 && key <= gmsZK[z].z + 0.5) return z;
    return -1;
}
vec2 gmsVoice(int z, float f, float t, float held, float v){
    vec4 A = gmsZA[z], Bz = gmsZB[z];
    float nFr = A.w, sus = Bz.z;
    float te = t * ((sus > 0.5) ? 1.0 : clamp(f / A.x, 0.7, 1.45));
    float u = min(te * Bz.y, nFr - 1.001);
    float fi = floor(u), fw = u - fi; fw = fw * fw * (3.0 - 2.0 * fw);
    int nP = int(A.z);
    uint zoff = uint(Bz.x);
    float gate = (t < held) ? 1.0 : exp(-(t - held) * ((sus > 0.5) ? Bz.w : 3.0));
    int nU = 28 + int(step(1.0e9, f));                 // runtime-opaque bound: keeps the loop rolled
    vec2 s2 = vec2(0.0);
    for (int k2 = 1; k2 <= nU; k2++){
        if (k2 > nP) break;
        float fk = float(k2) * f * sqrt(1.0 + A.y * float(k2 * k2));
        if (fk > 15500.0) break;
        uint row = zoff + uint(k2 - 1) * uint(nFr);
        float d0 = gmsB(row + uint(fi));
        float d1 = gmsB(row + uint(min(fi + 1.0, nFr - 1.0)));
        float db = mix(d0, d1, fw) * 0.3294118 - 84.0; // 0..255 -> -84..0 dB
        db -= 0.55 * float(k2 - 1);                    // SC-55 per-note brightness
        db += (0.787 - v) * 2.2 * float(k2 - 1) * -1.0; // soft = duller (generic tilt)
        float a2 = exp2(db * 0.1660964);               // 10^(db/20)
        // Per-partial stereo. This used to be ONE constant (+1.7 rad on the right) for every
        // partial of every note of every program, which is why --gm-sms read narrow and flat
        // next to --sms (whose life24 curves carry measured per-partial coefficients).
        // Deterministic and stable by construction: a golden-ratio phase offset decorrelates
        // neighbouring partials without ever repeating, and a gentle monotonic level spread
        // puts low partials near centre and higher ones progressively wider. The +-sp split
        // sums back to the mono source, so nothing cancels in a fold-down.
        // ORBAN, evaluated per partial. Orban (--pseudo 3) is an LTI pair
        //     HL = 1 + 0.40*e,  HR = 1 - 0.40*e,  e = exp(-2pi*i*f*0.009) * f/sqrt(f^2+250^2)
        // so instead of filtering audio and re-measuring it, the response is evaluated at each
        // partial's own frequency. Exact, free, and correct under transposition (the comb lands
        // on the real pitch, not the zone root). Bass -> mono via the same 250 Hz highpass.
        // Written as a complex multiply on the oscillator, so no atan/length in the inner loop:
        //     Im{(1 +- c) * e^(i*ph)} = sin(ph) +- (c.x*sin(ph) + c.y*cos(ph))
        float hpf = fk * inversesqrt(fk * fk + 62500.0);
        // Placement was a function of FREQUENCY ALONE, so every note of every program met the
        // same comb and two notes an octave apart landed in the same place — dense passages
        // stacked into one image no matter how deep the comb went. Two cheap terms fix that:
        //   * per NOTE: the comb delay is spread +-27% by a golden-ratio hash of the semitone,
        //     so adjacent notes get differently-placed notches and chords spread out.
        //   * per PROGRAM FAMILY: bass stays tight (a wide bass smears the low end), strings,
        //     ensemble and organ open up, everything else keeps the reference width.
        float nn_  = 12.0 * log2(max(f, 20.0) * 0.00227272727);        // semitone index re A440
        float jit_ = fract(nn_ * 0.6180339887 + 0.37) - 0.5;
        float dly_ = 0.009 * (1.0 + 0.55 * jit_);
        int   fam_ = int(gmsZK[z].x) / 8;
        float wpr_ = (fam_ == 4) ? 0.45                                 // 32-39 bass
                   : (fam_ == 5 || fam_ == 6) ? 1.25                    // 40-55 strings/ensemble
                   : (fam_ == 2) ? 1.15                                 // 16-23 organ
                   : 1.0;
        float thc = -6.2831853 * dly_ * fk;
        vec2  cc  = min(0.85 * wpr_, 0.95) * hpf * vec2(cos(thc), sin(thc));
        float ph  = 6.2831853 * fk * t;
        float sp_ = sin(ph), cp_ = cos(ph);
        float dd_ = cc.x * sp_ + cc.y * cp_;
        s2 += a2 * vec2(sp_ + dd_, sp_ - dd_);
    }
    return s2 * gate * (0.25 + 0.75 * v * v) * min(t * 90.0, 1.0) * gmsZK[z].w;
}"""]
    return "\n".join(g) + "\n", total_u4, rep
