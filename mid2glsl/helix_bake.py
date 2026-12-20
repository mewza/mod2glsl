# helix_bake.py — --helix for mid2glsl: bake the Surrealizer Helix 4-channel
# IR INTO the baked samples (the MOD2GLSL --helix v2 design, adapted to the
# GM/SF + piano7 zone model):
#   RING by CLASS — pads -> Back pair (BL/BR), strings/leads/piano -> Front
#   pair (FL/FR), kick+bass+drums -> FC (phantom center = FL+FR mix, mono).
#   Kick/bass keep an LF BYPASS (<140 Hz stays dry — the Surrealizer ENV-IR
#   lesson: convolving the low end smears the punch).
# Pair classes produce a TRUE STEREO zone (left ear = FL IR, right ear = FR);
# an already-stereo input (--pseudo chain) is convolved per channel.
# ⚠ Helix.irs is a linear-phase FIR whose taps start at N/2 (8192 = 170.7 ms
# of EXACT zeros) — trimmed here, or every attack goes silent ("staccato").
# Loops are convolved EXACTLY CIRCULARLY (FFT of a tile that covers the IR),
# i.e. the ring tail folds back into the loop and the seam stays seamless;
# one-shots keep their ring-out up to the zone byte cap.

import numpy as np

import os as _hos
_IRS_PATH = _hos.path.join(_hos.path.dirname(_hos.path.abspath(__file__)), '..', 'mod2glsl', 'irs', 'helix.irs')
_QCOL = {'FL': 0, 'FR': 1, 'BL': 2, 'BR': 3}
_PAIR = {'pad': ('BL', 'BR'), 'strings': ('FL', 'FR'), 'lead': ('FL', 'FR')}
_WET = {'pad': 1.0, 'strings': 0.9, 'lead': 0.85, 'drum': 0.5,
        'kick': 0.45, 'bass': 0.55}
_LF_BYPASS = ('kick', 'bass')

_raw = None
def _load():
    global _raw
    if _raw is None:
        import struct
        b = open(_IRS_PATH, 'rb').read()
        assert b[:4] == b'RIFF' and b[8:12] == b'WAVE', "not a RIFF/WAVE .irs"
        pos, nch, sr, data = 12, 0, 0, None
        while pos + 8 <= len(b):
            cid = b[pos:pos+4]; sz = struct.unpack('<I', b[pos+4:pos+8])[0]
            if cid == b'fmt ':
                _, nch, sr = struct.unpack('<HHI', b[pos+8:pos+16])
            elif cid == b'data':
                data = b[pos+8:pos+8+sz]
            pos += 8 + sz + (sz & 1)
        _raw = (np.frombuffer(data, dtype='<f4').reshape(-1, nch).astype(float), sr)
    return _raw

_cache = {}
def _ir(quad, sr):
    """quadrant IR: onset-trimmed (kills the 170.7 ms pre-delay), linearly
    resampled 48k -> the zone's bake rate, unit peak.
    ⚠ Helix.irs ships the SAME mono IR in all 4 columns (verified byte-equal),
    so quadrant columns alone can never make stereo — in MOD2GLSL the width
    came from tracker channel panning. Here each L/R pair ear gets the mono
    room through complementary bounded-group-delay random phase (the Kendall
    decorrelation; bass < ~300 Hz stays phase-coherent so the low end and any
    mono fold-down survive). Front and Back pairs use different seeds."""
    key = (quad, int(sr))
    if key not in _cache:
        arr, isr = _load()
        base = (0.5 * (arr[:, 0] + arr[:, 1]) if quad == 'FC'
                else arr[:, _QCOL[quad]])
        on = int(np.argmax(np.abs(base) > 1e-6 * (np.abs(base).max() or 1.0)))
        base = base[max(0, on - 8):]
        # band-limited FFT resample 48k -> bake rate. The Helix IR is SPARSE
        # (isolated delay taps): point-sampling interpolation lands between
        # the spikes and returns silence — spectral truncation keeps the energy
        n = max(2, int(len(base) * sr / isr))
        _X = np.fft.rfft(base)
        ir = np.fft.irfft(_X[:n // 2 + 1], n) * (n / len(base))
        if quad != 'FC':
            seed = 77 if quad[0] == 'F' else 99
            sgn = 1.0 if quad[1] == 'L' else -1.0
            nf = int(2 ** np.ceil(np.log2(len(ir) + int(0.01 * sr) + 1)))
            fr = np.fft.rfftfreq(nf, 1.0 / sr)
            rng = np.random.default_rng(seed)
            nb = max(8, int(sr / 2 / 150))     # coarse grid -> group delay < ~3 ms
            gp = rng.uniform(-np.pi, np.pi, nb + 2)
            ph = np.interp(np.linspace(0, nb + 1, fr.size), np.arange(nb + 2), gp)
            ph *= fr / np.sqrt(fr * fr + 300.0 ** 2)
            ir = np.fft.irfft(np.fft.rfft(ir, nf) * np.exp(1j * sgn * ph),
                              nf)[:len(ir) + int(0.008 * sr)]
        _cache[key] = ir / (np.abs(ir).max() or 1.0)
    return _cache[key]

def _xfade_lp(f):
    return 1.0 / (1.0 + (f / 140.0) ** 4)      # zero-phase LF-bypass crossover

def _proc(pre, loop, sr, quad, w, lf, cap):
    """one channel through one quadrant IR; returns (pre, loop) arrays.
    pre is filtered with the loop appended (junction continuity); the loop is
    convolved circularly on a tile that covers the whole IR (exact seam)."""
    pre = np.asarray(pre, float); loop = np.asarray(loop, float)
    ir = _ir(quad, sr)
    if len(loop):
        cat = np.concatenate([pre, loop])
        n = int(2 ** np.ceil(np.log2(len(cat) + len(ir) + 1)))
        wet_pre = np.fft.irfft(np.fft.rfft(cat, n) * np.fft.rfft(ir, n), n)[:len(pre)]
        K = max(2, int(np.ceil((len(ir) + len(loop)) / len(loop))))
        tl = np.tile(loop, K)
        wet_loop = np.fft.irfft(np.fft.rfft(tl) * np.fft.rfft(ir, len(tl)),
                                len(tl))[:len(loop)]
        dry_p, dry_l = pre, loop
    else:
        full = min(len(pre) + len(ir) - 1, int(cap))
        n = int(2 ** np.ceil(np.log2(len(pre) + len(ir) + 1)))
        wet_pre = np.fft.irfft(np.fft.rfft(pre, n) * np.fft.rfft(ir, n), n)[:full]
        wet_loop = np.zeros(0)
        dry_p = np.concatenate([pre, np.zeros(full - len(pre))])
        dry_l = np.zeros(0)
    _wc = np.concatenate([wet_pre, wet_loop]); _dc = np.concatenate([dry_p, dry_l])
    s = ((np.sqrt(np.mean(_dc * _dc)) + 1e-9)
         / (np.sqrt(np.mean(_wc * _wc)) + 1e-9))  # RMS-match the wet path (peak
    # matching crushed sustains ~6 dB; the byte pack re-normalizes peaks anyway)
    out_p = (1.0 - w) * dry_p + w * s * wet_pre
    out_l = (1.0 - w) * dry_l + w * s * wet_loop
    if lf:
        # below ~140 Hz the DRY signal wins (zero-phase magnitude crossover)
        if len(out_p):
            n2 = int(2 ** np.ceil(np.log2(len(out_p) + 64)))
            f = np.fft.rfftfreq(n2, 1.0 / sr); lp = _xfade_lp(f)
            out_p = (np.fft.irfft(np.fft.rfft(dry_p, n2) * lp, n2)[:len(out_p)]
                     + np.fft.irfft(np.fft.rfft(out_p, n2) * (1 - lp), n2)[:len(out_p)])
        if len(out_l):
            K = max(2, int(np.ceil(1024.0 / len(out_l))))
            f = np.fft.rfftfreq(K * len(out_l), 1.0 / sr); lp = _xfade_lp(f)
            dt = np.tile(dry_l, K); ot = np.tile(out_l, K)
            out_l = (np.fft.irfft(np.fft.rfft(dt) * lp, len(dt))[:len(out_l)]
                     + np.fft.irfft(np.fft.rfft(ot) * (1 - lp), len(ot))[:len(out_l)])
    return out_p, out_l

def _trim_tail(chans):
    """one-shot ring-out: cut the joint sub−60 dB tail (an impulse-like IR
    'grows' a zone by thousands of near-silent samples otherwise)."""
    pk = max(np.abs(c).max(initial=0.0) for c in chans) + 1e-9
    end = 0
    for c in chans:
        nz = np.nonzero(np.abs(c) > 1e-3 * pk)[0]
        if len(nz): end = max(end, int(nz[-1]) + 32)
    return [c[:max(end, 1)] for c in chans]

def helix_zone(pre, loop, sr, cls, wet, cap, stereo_in=None):
    """One zone through the Helix room.
    Returns (pre, loop) lists for a MONO result (FC classes, mono input), or
    (preL, preR, loopL, loopR) lists for a STEREO result (pair classes, or any
    already-stereo --pseudo input)."""
    w = max(0.0, min(1.0, float(wet) * _WET.get(cls, 1.0)))
    lf = cls in _LF_BYPASS
    pair = _PAIR.get(cls)
    if stereo_in is not None:
        pL, pR, lL, lR = stereo_in
        qL, qR = pair if pair else ('FC', 'FC')
        aL = _proc(pL, lL, sr, qL, w, lf, cap)
        aR = _proc(pR, lR, sr, qR, w, lf, cap)
        pl, pr = ((aL[0], aR[0]) if len(aL[1]) else _trim_tail([aL[0], aR[0]]))
        return list(pl), list(pr), list(aL[1]), list(aR[1])
    if pair is None:
        m = _proc(pre, loop, sr, 'FC', w, lf, cap)
        mp = m[0] if len(m[1]) else _trim_tail([m[0]])[0]
        return list(mp), list(m[1])
    aL = _proc(pre, loop, sr, pair[0], w, lf, cap)
    aR = _proc(pre, loop, sr, pair[1], w, lf, cap)
    pl, pr = ((aL[0], aR[0]) if len(aL[1]) else _trim_tail([aL[0], aR[0]]))
    return list(pl), list(pr), list(aL[1]), list(aR[1])
