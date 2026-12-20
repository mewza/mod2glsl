# pseudo_bake.py — offline pseudostereo bake: one mono sample -> a stereo pair.
# --pseudo N numbering follows the user's Pseudostereo-1 folder:
#   1 Lauridsen   2 Schroeder   3 Orban (default)   4 Gerzon   5 ADT
#   6 Inverted Chorus   7 Kendall
# Zones are [pre | loop]; the loop must stay seamless after processing:
#   * LTI modes (1,2,3,4,7): pre is filtered with the loop appended (so the
#     junction sees its real continuation); the loop is filtered CIRCULARLY —
#     FFT of an exact K-tile only has energy on multiples-of-K bins, so the
#     filtered tile is still ll-periodic and any one period is seamless.
#   * Time-varying modes (5,6): the LFO depth ramps to zero over the last
#     40 ms of pre and the loop holds a constant delay (a static comb), done
#     as an exact circular FFT delay — seamless again.
# Levels: mid (L+R)/2 RMS is matched back to the mono source, then the stereo
# peak is capped at the mono peak so downstream byte quantization never clips.

import numpy as np

def _pan_spec(x, sr, seed, nb=96):
    """mode 8 analysis: a CONTENT-derived stereo spec for this sample, as curves
    over log-frequency that _H interpolates onto whatever grid it is called with
    (so pre and loop get the identical filter and the loop stays seamless).

    Classic pseudostereo picks placement blind: a comb sends band N left and N+1
    right whether or not they are the same instrument's harmonics, which tears one
    source across the field and combs away in mono. This measures the sample first:

      * tonality per band (spectral flatness) separates partials from noise/air.
      * IID  = a SLOW level tilt over log-frequency (period ~1.5 octaves, +-2.5 dB).
        Slow means neighbouring harmonics move together instead of alternating.
      * ICC  = phase decorrelation applied ONLY where tonality is low. Tonal
        partials keep phi ~ 0, so they sum back perfectly in mono; noise and air
        get the width. This is the parametric-stereo split (level vs correlation).
      * SBR  = above the sample's own bandwidth edge the curves are REPLICATED
        from the top measured octave, so band-extended HF inherits a coherent
        placement instead of landing wherever the filter happened to be.

    Returns (f_ref, iid_db, phi_rad) for interpolation."""
    x = np.asarray(x, float)
    n = int(2 ** np.ceil(np.log2(max(len(x), 1024))))
    X = np.abs(np.fft.rfft(x, n)) + 1e-12
    f = np.fft.rfftfreq(n, 1.0 / sr)
    nyq = sr * 0.5
    f_ref = np.geomspace(20.0, max(nyq, 40.0), nb)
    # per-band spectral flatness: geometric/arithmetic mean of |X| in a 1/3-octave span
    ton = np.zeros(nb)
    for i, fc in enumerate(f_ref):
        sel = (f >= fc / 1.12) & (f <= fc * 1.12)
        if sel.sum() < 3:
            ton[i] = 1.0; continue
        b = X[sel]
        flat = np.exp(np.mean(np.log(b))) / np.mean(b)     # 1 = noise, ->0 = tonal
        ton[i] = float(np.clip(1.0 - flat, 0.0, 1.0))      # 1 = tonal, 0 = noise
    # bandwidth edge: last band still within 60 dB of the loudest band
    bnd = np.array([X[(f >= fc / 1.12) & (f <= fc * 1.12)].mean()
                    if ((f >= fc / 1.12) & (f <= fc * 1.12)).sum() else 1e-12
                    for fc in f_ref])
    top = int(np.max(np.where(bnd > bnd.max() * 1e-3)[0])) if np.any(bnd > bnd.max() * 1e-3) else nb - 1
    # PLACEMENT: monotonic bass -> treble, the way a real keyboard/ensemble sits in
    # front of you. The first version used a random walk over frequency, which put
    # neighbouring bands on arbitrary sides and read as tonal unevenness rather than
    # width on a single coherent instrument (user A/B'd it against Orban and Orban won).
    # A gentle S-curve over log-frequency keeps every harmonic family moving together.
    rng = np.random.default_rng(seed)
    lo, hi = 120.0, min(8000.0, max(nyq * 0.45, 500.0))
    u = np.clip((np.log2(np.maximum(f_ref, 1.0) / lo)) / np.log2(hi / lo), 0.0, 1.0)
    spread = np.sin(np.pi * (u - 0.5))                  # -1 (bass) .. +1 (treble), smooth
    side = 1.0 if (seed & 1) else -1.0                  # which way the instrument faces
    hp = f_ref / np.sqrt(f_ref * f_ref + 200.0 ** 2)    # bass stays mono
    iid_db = 12.0 * side * spread * hp
    # a little per-band jitter ONLY on the diffuse part, so noise does not sit on one axis
    jit = np.convolve(rng.uniform(-1.0, 1.0, nb), np.hanning(9) / np.hanning(9).sum(), mode="same")
    phi = 1.15 * jit * (1.0 - ton) * hp                 # width only where it is noise
    # SBR above the sample's own bandwidth edge. The three parameters need DIFFERENT
    # continuations: placement is monotonic, so it HOLDS at the edge value (cycling it
    # would zigzag the treble back toward the bass side); the diffuse character and the
    # tonality mask are patched cyclically from the top octave, so band-extended HF gets
    # varied width instead of one frozen value.
    if top < nb - 1:
        oct_lo = int(np.searchsorted(f_ref, f_ref[top] / 2.0))
        src = np.arange(oct_lo, top + 1)
        iid_db[top + 1:] = iid_db[top]                     # hold the placement
        if len(src) >= 2:
            for i in range(top + 1, nb):
                j = src[(i - top - 1) % len(src)]
                phi[i] = phi[j]; ton[i] = ton[j]           # patch width + tonality
    return f_ref, iid_db, phi, ton


def _H(n, sr, mode, seed, pan=None):
    """complementary transfer pair (HL, HR) on the rfft grid of length n."""
    f = np.fft.rfftfreq(n, 1.0 / sr)
    if mode == 9:                            # Orban comb steered by the parametric analysis
        f_ref, iid_db, phi, ton = pan
        g = np.interp(f, f_ref, iid_db, left=0.0, right=iid_db[-1])
        t = np.interp(f, f_ref, ton,    left=1.0, right=ton[-1])
        aL = 10.0 ** (+g / 40.0); aR = 10.0 ** (-g / 40.0)
        hp = f / np.sqrt(f * f + 250.0 ** 2)             # bass stays mono, as in Orban
        d = 0.40 * (0.30 + 0.70 * (1.0 - t))             # full comb on noise, a touch on tone
        e = np.exp(-2j * np.pi * f * 0.009) * hp * d
        return aL * (1.0 + e), aR * (1.0 - e)
    if mode == 8:                            # parametric: content-derived IID + ICC
        f_ref, iid_db, phi = pan[0], pan[1], pan[2]
        g = np.interp(f, f_ref, iid_db, left=0.0, right=iid_db[-1])
        p = np.interp(f, f_ref, phi,    left=0.0, right=phi[-1])
        aL = 10.0 ** (+g / 40.0); aR = 10.0 ** (-g / 40.0)   # +-g/2 dB per side
        return aL * np.exp(1j * p), aR * np.exp(-1j * p)
    if mode == 1:                            # Lauridsen: complementary comb pair
        e = np.exp(-2j * np.pi * f * 0.010)
        return 1 + 0.35 * e, 1 - 0.35 * e
    if mode == 2:                            # Schroeder: allpass cascades per ear
        def ap(d, g):
            e = np.exp(-2j * np.pi * f * d)
            return (e - g) / (1 - g * e)
        return (ap(0.0053, 0.5) * ap(0.0113, 0.5),
                ap(0.0079, 0.5) * ap(0.0151, 0.5))
    if mode == 4:                            # Gerzon shuffler: log-band energy swap
        hp = f / np.sqrt(f * f + 220.0 ** 2)             # bass stays mono
        w = 0.55 * np.cos(2 * np.pi * 0.8 *
                          np.log2(np.maximum(f, 1.0) / 400.0)) * hp
        return (1.0 + w).astype(complex), (1.0 - w).astype(complex)
    if mode == 7:                            # Kendall: complementary random phase
        rng = np.random.default_rng(seed)
        nb = max(8, int(sr / 2 / 150))       # coarse grid -> group delay < ~3 ms
        gp = rng.uniform(-np.pi, np.pi, nb + 2)
        ph = np.interp(np.linspace(0, nb + 1, f.size), np.arange(nb + 2), gp)
        ph *= f / np.sqrt(f * f + 300.0 ** 2)            # bass phase -> 0 (mono)
        return np.exp(1j * ph), np.exp(-1j * ph)
    # mode 3, Orban (default): comb only above ~250 Hz — the bass stays mono
    hp = f / np.sqrt(f * f + 250.0 ** 2)
    e = np.exp(-2j * np.pi * f * 0.009) * hp
    return 1 + 0.40 * e, 1 - 0.40 * e

def _filt_lin(x, sr, mode, seed, pan=None):
    n = int(2 ** np.ceil(np.log2(len(x) + 4096)))
    X = np.fft.rfft(x, n)
    HL, HR = _H(n, sr, mode, seed, pan)
    return np.fft.irfft(X * HL, n)[:len(x)], np.fft.irfft(X * HR, n)[:len(x)]

def _filt_circ(loop, sr, mode, seed, pan=None):
    K = max(2, int(np.ceil(max(1024.0, 0.06 * sr) / len(loop))))
    t = np.tile(loop, K)
    X = np.fft.rfft(t)
    HL, HR = _H(len(t), sr, mode, seed, pan)
    return (np.fft.irfft(X * HL, len(t))[:len(loop)],
            np.fft.irfft(X * HR, len(t))[:len(loop)])

def _tap_var(x, dly):
    """fractional-delay read x[i - dly[i]], zero before the start."""
    idx = np.arange(len(x)) - dly
    ok = idx >= 0.0
    i0 = np.clip(np.floor(idx).astype(int), 0, len(x) - 1)
    i1 = np.clip(i0 + 1, 0, len(x) - 1)
    fr = idx - np.floor(idx)
    return np.where(ok, x[i0] * (1 - fr) + x[i1] * fr, 0.0)

def _mod_pair(pre, loop, sr, mode):
    d0, dm, rHz = (0.022, 0.004, 0.9) if mode == 5 else (0.012, 0.005, 1.3)
    if len(pre):
        t = np.arange(len(pre)) / sr
        ramp = np.clip((len(pre) - 1 - np.arange(len(pre))) / (0.04 * sr + 1e-9), 0, 1)
        xd = _tap_var(pre, (d0 + dm * np.sin(2 * np.pi * rHz * t) * ramp) * sr)
        if mode == 5: pL, pR = pre + 0.15 * xd, 0.15 * pre + xd
        else:         pL, pR = pre + 0.5 * xd, pre - 0.5 * xd
    else:
        pL = pR = pre
    if len(loop):
        K = max(2, int(np.ceil(max(1024.0, 4 * d0 * sr) / len(loop))))
        tl = np.tile(loop, K)
        f = np.fft.rfftfreq(len(tl), 1.0 / sr)
        xd = np.fft.irfft(np.fft.rfft(tl) * np.exp(-2j * np.pi * f * d0),
                          len(tl))[:len(loop)]
        if mode == 5: lL, lR = loop + 0.15 * xd, 0.15 * loop + xd
        else:         lL, lR = loop + 0.5 * xd, loop - 0.5 * xd
    else:
        lL = lR = loop
    return pL, pR, lL, lR

def pseudo_pair(pre, loop, sr, mode, seed=1234):
    """mono (pre, loop) -> (preL, preR, loopL, loopR) lists, loop-seamless."""
    pre = np.asarray(pre, float); loop = np.asarray(loop, float)
    if len(pre) + len(loop) < 8:
        return list(pre), list(pre), list(loop), list(loop)
    if mode in (5, 6):
        pL, pR, lL, lR = _mod_pair(pre, loop, sr, mode)
    else:
        cat = np.concatenate([pre, loop]) if len(loop) else pre
        # mode 8 measures the WHOLE zone once, so pre and loop share one filter
        pan = _pan_spec(cat, sr, seed) if mode in (8, 9) else None
        cL, cR = _filt_lin(cat, sr, mode, seed, pan)
        pL, pR = cL[:len(pre)], cR[:len(pre)]
        if len(loop):
            lL, lR = _filt_circ(loop, sr, mode, seed, pan)
        else:
            lL = lR = loop[:0]
    x = np.concatenate([pre, loop])
    L = np.concatenate([pL, lL]); R = np.concatenate([pR, lR])
    mid = 0.5 * (L + R)
    g = (np.sqrt(np.mean(x * x)) + 1e-9) / (np.sqrt(np.mean(mid * mid)) + 1e-9)
    g = min(g, 1.6)
    pk = np.max(np.abs(x)) + 1e-9
    m = max(np.max(np.abs(L), initial=0.0), np.max(np.abs(R), initial=0.0)) * g
    if m > pk:
        g *= pk / m
    return list(pL * g), list(pR * g), list(lL * g), list(lR * g)


def junction_xfade(pre, loop, sr):
    """Force pre->loop ENTRY continuity after any processing chain: crossfade
    the last ~8 ms of pre into the loop's TAIL — in steady state loop[0]'s
    predecessor is loop[-1], so landing pre there makes the entry seam
    identical to the wrap seam. Fixes the first-pass clicks from time-varying
    pseudo taps, LF-bypass edge droop, and independent normalizations."""
    pre = np.asarray(pre, float); loop = np.asarray(loop, float)
    if not len(pre) or not len(loop):
        return list(pre)
    J = int(min(len(loop), len(pre), max(32, 0.008 * sr)))
    t = np.linspace(0.0, 1.0, J, endpoint=False)
    out = pre.copy()
    out[-J:] = pre[-J:] * (1.0 - t) + loop[-J:] * t
    return list(out)
