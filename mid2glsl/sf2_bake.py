# sf2_bake.py — `--sf <file.sf2>` support for mid2glsl: bake REAL soundfont samples
# (per-song, budget-capped) into GLSL const arrays for the --gm engine.
#
# The whole point: an SC-55-style GM soundfont is a ROMpler bank — short attack
# snippets + tiny loops (Scc1t2.sf2: median sample 2057 frames, median LOOP just
# 178). That is exactly the [pre | loop cycle] model --inst piano6 already plays
# from const data. This module generalizes that machinery per-program:
#   parse MIDI usage -> rank programs -> pick sf2 zones for the keys actually
#   played -> mono/8-bit/downsampled bake -> uvec4 blob + per-zone param table
#   -> sfZone()/sfVoice()/sfDrum() GLSL, dispatched at the top of gmVoice/gmDrum.
# Programs that don't fit the budget fall back to the SC-55-fitted FM voices.
#
# Budget: the caller passes reserve_vec4 (from --sf-kb); we bake to fit and the
# caller measures the ACTUAL emitted slots and shrinks the melody budget by that
# (no chicken-and-egg: usage comes from the raw pre-shed note list).
# Byte-pack layout matches piano6 exactly: 16 bytes/uvec4, byte j of word k =
# sample 16e+4k+j, signed offset-128, /127. reshard_const_uvec4 handles >1024.

import struct

# sf2 generator ids we honour
G_STARTLOOP_COARSE = 45; G_KEYRANGE = 43; G_VELRANGE = 44; G_ATTEN = 48
G_COARSE = 51; G_FINE = 52; G_SAMPLEID = 53; G_MODES = 54; G_ROOT = 58
G_INSTRUMENT = 41
G_ATTACK = 34; G_HOLD = 35; G_DECAY = 36; G_SUSTAIN = 37; G_RELEASE = 38

def _chunks(d, off, end):
    while off < end - 7:
        cid = d[off:off+4].decode('latin1'); sz = struct.unpack('<I', d[off+4:off+8])[0]
        yield cid, off + 8, sz
        off += 8 + sz + (sz & 1)

def parse_sf2(path):
    """RIFF sfbk → dict: presets[(bank,prog)] = [zone,...]; each zone has key/vel
    range, rootHz, sample slice + loop, volEnv seconds, attenuation."""
    d = open(path, 'rb').read()
    assert d[:4] == b'RIFF' and d[8:12] == b'sfbk', "not an sf2"
    pos = {}
    for cid, off, sz in _chunks(d, 12, len(d)):
        if cid == 'LIST':
            for c2, o2, s2 in _chunks(d, off + 4, off + sz):
                pos[c2] = (o2, s2)
    def tbl(name, rec):
        o, s = pos[name]; return [d[o+i*rec:o+(i+1)*rec] for i in range(s // rec)]
    phdr = tbl('phdr', 38); pbag = tbl('pbag', 4); pgen = tbl('pgen', 4)
    inst = tbl('inst', 22); ibag = tbl('ibag', 4); igen = tbl('igen', 4)
    shdr = tbl('shdr', 46)
    so, ss = pos['smpl']
    smpl = memoryview(d)[so:so+ss]                     # int16 LE frames

    def gens(gtbl, lo, hi):
        out = {}
        for g in gtbl[lo:hi]:
            op, amt = struct.unpack('<HH', g)
            out[op] = amt
        return out

    def s16(v): return v - 65536 if v >= 32768 else v

    samples = []
    for r in shdr[:-1]:                                # last = EOS terminator
        st, en, ls, le, sr, pitch, corr = struct.unpack('<IIIIIBb', r[20:42])
        link, stype = struct.unpack('<HH', r[42:46])
        samples.append(dict(start=st, end=en, ls=ls, le=le, rate=sr,
                            pitch=pitch, corr=corr, type=stype, link=link))

    # instrument -> zones (global zone gens inherited)
    def inst_zones(ii):
        b0 = struct.unpack('<H', inst[ii][20:22])[0]
        b1 = struct.unpack('<H', inst[ii+1][20:22])[0]
        zones, glob = [], {}
        for b in range(b0, b1):
            g0 = struct.unpack('<H', ibag[b][0:2])[0]
            g1 = struct.unpack('<H', ibag[b+1][0:2])[0]
            gg = gens(igen, g0, g1)
            if G_SAMPLEID not in gg:
                glob = gg; continue
            z = dict(glob); z.update(gg); zones.append(z)
        return zones

    presets = {}
    for pi in range(len(phdr) - 1):
        prog, bank = struct.unpack('<HH', phdr[pi][20:24])
        b0 = struct.unpack('<H', phdr[pi][24:26])[0]
        b1 = struct.unpack('<H', phdr[pi+1][24:26])[0]
        zs = []
        for b in range(b0, b1):
            g0 = struct.unpack('<H', pbag[b][0:2])[0]
            g1 = struct.unpack('<H', pbag[b+1][0:2])[0]
            gg = gens(pgen, g0, g1)
            if G_INSTRUMENT not in gg: continue        # preset-global zone: skip (v1)
            for z in inst_zones(gg[G_INSTRUMENT]):
                zz = dict(z)
                # preset-level coarse/fine/atten/PAN are ADDITIVE per spec;
                # preset key/vel ranges INTERSECT the instrument zone's (fonts
                # like 32MbGMStereo build their vel layers + hard-pan detune
                # doubling at the PRESET level — dropping these exploded every
                # preset into N identical-looking copies)
                for op in (G_COARSE, G_FINE, G_ATTEN, 17, 8):
                    if op in gg: zz[op] = s16(zz.get(op, 0)) + s16(gg[op])
                ok = True
                for op in (G_KEYRANGE, G_VELRANGE):
                    if op in gg:
                        plo, phi = gg[op] & 0xFF, (gg[op] >> 8) & 0xFF
                        zlo, zhi = zz.get(op, 0x7F00) & 0xFF, (zz.get(op, 0x7F00) >> 8) & 0xFF
                        lo, hi = max(plo, zlo), min(phi, zhi)
                        if lo > hi: ok = False; break
                        zz[op] = lo | (hi << 8)
                if ok: zs.append(zz)
        if zs: presets[(bank, prog)] = zs

    def zone_info(z):
        kr = z.get(G_KEYRANGE, 0x7F00)
        lo, hi = kr & 0xFF, (kr >> 8) & 0xFF
        vr = z.get(G_VELRANGE, 0x7F00)
        vlo, vhi = vr & 0xFF, (vr >> 8) & 0xFF
        s = samples[z[G_SAMPLEID]]
        s2 = None                                      # stereo partner (L/R pair)
        if s['type'] in (2, 4):
            li = s.get('link', 0)
            if 0 <= li < len(samples) and samples[li]['type'] in (2, 4):
                s2 = samples[li]
        root = z.get(G_ROOT, s['pitch'])
        if root > 127: root = 60
        cents = s['corr'] + s16(z.get(G_FINE, 0)) + 100 * s16(z.get(G_COARSE, 0))
        # SPEC SIGN: positive correction/tune = "reproduce at HIGHER pitch" -> the
        # effective root must go DOWN (rate = f/root goes up). Adding the cents
        # played every corrected zone flat/backwards - THE 'samples sound detuned' bug
        # (a +-1-semitone coarseTune zone landed 2 semitones off).
        rootHz = 440.0 * 2.0 ** ((root - 69) / 12.0 - cents / 1200.0)
        tc = lambda op, dflt: 2.0 ** (s16(z.get(op, dflt)) / 1200.0)
        susCb = z.get(G_SUSTAIN, 0)
        return dict(lo=lo, hi=hi, vlo=vlo, vhi=vhi, rootHz=rootHz, samp=s, samp2=s2,
                    pan=max(-1.0, min(1.0, s16(z.get(17, 0)) / 1000.0)),
                    fcHz=8.176 * 2.0 ** (max(1500, min(13500, s16(z.get(8, 13500)))) / 1200.0),
                    sid=(s['start'], s['end']), stype=s['type'],
                    looped=(z.get(G_MODES, 0) & 3) in (1, 3),
                    attack=tc(G_ATTACK, -12000), hold=tc(G_HOLD, -12000),
                    decay=tc(G_DECAY, -12000), release=tc(G_RELEASE, -12000),
                    sus=10.0 ** (-min(susCb, 1000) / 200.0),
                    atten=10.0 ** (-min(max(s16(z.get(G_ATTEN, 0)), 0), 1440) / 200.0 * 0.4))
        # NB ×0.4 on attenuation: hardware applies cB attenuation at ~0.4 scale
        # (fluidsynth EMU8000 behaviour) — full-scale makes quiet presets vanish.

    return dict(presets=presets, smpl=smpl, zone_info=zone_info)

# ── usage analysis + zone picking ────────────────────────────────────────────────

def _usage(raw_notes):
    """raw 8-tuples (onT,dT,n,v,gT,bd,ex,pg) → {prog: {'keys':{k:weight}, 'w':total}}."""
    use = {}
    for t in raw_notes:
        n, v, pg = t[2], t[3], t[7]
        u = use.setdefault(pg, {'keys': {}, 'w': 0.0})
        w = (t[1] + 1) * (0.3 + 0.7 * v / 127.0)
        u['keys'][n] = u['keys'].get(n, 0.0) + w
        u['w'] += w
    return use

# Programs whose GM engine voice is the GENERIC 2-op FM fallback — every other
# family has a dedicated, SC-55-spectrally-fitted recipe (mean err 0.034), so in
# hybrid mode only these (plus drums) get soundfont samples.
WEAK_PROGS = set(range(96, 104)) | set(range(120, 128))     # SynthFX + SFX families

# MOD-style drum placement when the font's kit zones carry no pan of their
# own — the classic SC-55 kit image: kick/snare center, hats right, toms
# swept L->R, crash left / ride right
_GM_DRUM_PAN = {36: 0.0, 35: 0.0, 38: 0.0, 40: 0.0,
                42: 0.25, 44: 0.25, 46: 0.3,
                41: -0.5, 43: -0.3, 45: -0.1, 47: 0.1, 48: 0.3, 50: 0.5,
                49: -0.4, 57: 0.45, 51: 0.4, 59: 0.4, 53: 0.4,
                39: 0.15, 54: 0.2, 56: -0.2, 69: 0.3, 70: 0.3,
                60: -0.25, 61: 0.25, 62: -0.3, 63: 0.3, 64: -0.35}

def _pick_zones(sf, use, melodic='weak'):
    """For each used program: the vel~100 zones covering the used key span —
    1 anchor at the weighted-median key, a 2nd if the span exceeds 18 semis.
    Drums (prog 128): one zone per used drum note. Returns pick list (unbudgeted),
    ranked most-important-first."""
    zi = sf['zone_info']
    picks = []
    for pg in sorted(use, key=lambda p: -use[p]['w']):
        keys = use[pg]['keys']
        if pg != 128:
            if melodic == 'weak' and pg not in WEAK_PROGS:
                continue                    # hybrid: modeled program stays on its FM voice
            if isinstance(melodic, (set, frozenset)) and pg not in melodic:
                continue                    # hybrid list: only the named programs get samples
        if pg == 128:
            zs = sf['presets'].get((128, 0)) or next(
                (v for (b, _), v in sf['presets'].items() if b == 128), None)
            if not zs: continue
            infos = [zi(z) for z in zs]
            infos.sort(key=lambda i: i['stype'] == 2)          # mono/left before stereo-right
            for nn in sorted(keys, key=lambda k: -keys[k]):
                cand = [i for i in infos if i['lo'] <= nn <= i['hi'] and i['vlo'] <= 100 <= i['vhi']] \
                    or [i for i in infos if i['lo'] <= nn <= i['hi']]
                if cand:
                    picks.append(dict(prog=128, lo=nn, hi=nn, info=cand[0],
                                      w=keys[nn], drum=True,
                                      dpan=(cand[0].get('pan', 0.0) or _GM_DRUM_PAN.get(nn, 0.0))))
            continue
        zs = sf['presets'].get((0, pg))
        if not zs: continue
        infos = [zi(z) for z in zs]
        infos = [i for i in infos if i['vlo'] <= 100 <= i['vhi']] or infos
        infos.sort(key=lambda i: i['stype'] == 2)     # prefer mono/left over the RIGHT of a stereo pair
        ks = sorted(keys)
        tot = sum(keys.values()); acc = 0.0; med = ks[0]
        for k in ks:
            acc += keys[k]
            if acc >= tot * 0.5: med = k; break
        def zone_for(k):
            c = [i for i in infos if i['lo'] <= k <= i['hi']]
            z = c[0] if c else (min(infos, key=lambda i: min(abs(i['lo']-k), abs(i['hi']-k))) if infos else None)
            if z is None or z.get('samp2') is not None: return z
            # pan-paired DISTINCT samples = true stereo recordings (attach);
            # same-sample hard-pan detune doubles stay mono — that width is
            # the runtime --exp detune's job, and baking two identical byte
            # streams would buy nothing
            for q in infos:
                if (q is not z and q['samp'] is not z['samp']
                        and (q['lo'], q['hi'], q['vlo'], q['vhi']) == (z['lo'], z['hi'], z['vlo'], z['vhi'])
                        and abs(q.get('pan', 0.0) - z.get('pan', 0.0)) >= 0.4):
                    if z.get('pan', 0.0) > q.get('pan', 0.0):
                        return dict(z, samp=q['samp'], samp2=z['samp'])
                    return dict(z, samp2=q['samp'])
            return z
        anchors = [(med, zone_for(med))]
        if ks[-1] - ks[0] > 18:
            far = ks[-1] if (ks[-1] - med) >= (med - ks[0]) else ks[0]
            zf = zone_for(far)
            if zf is not None and zf is not anchors[0][1]: anchors.append((far, zf))
        seen = set()
        for j, (k, z) in enumerate(a for a in anchors if a[1] is not None):
            zid = z['sid']                            # dedup by SAMPLE, not zone object —
            if zid in seen: continue                  # stereo-pair twins share key range
            seen.add(zid)
            # each anchor COVERS a key sub-span: split the used span between anchors
            lo, hi = (ks[0], ks[-1]) if len(anchors) == 1 else \
                     ((ks[0], (med + ks[-1]) // 2) if k <= med else ((med + ks[-1]) // 2 + 1, ks[-1]))
            picks.append(dict(prog=pg, lo=lo, hi=hi, info=z,
                              w=use[pg]['w'] * (1.0 if j == 0 else 0.45), drum=False))
    # drums FIRST: kit hits are ~1.6 KB each and the FM fallback kit is the
    # proven click source (beater-click kick, instant noise attacks) — a baked
    # kit beats one more melodic multisample every time
    picks.sort(key=lambda p: (not p['drum'],
                              not (32 <= p['prog'] <= 39),   # bass right after kit
                              -p['w']))
    return picks

# ── bake ─────────────────────────────────────────────────────────────────────────

def _aa(x, ratio):
    """band-limit BEFORE decimating — integer-ratio linear resampling PICKS
    every Nth sample (no filter), aliasing sharp attacks into baked-in crackle
    at every note-on (FluidSynth on the same font: zero spikes; we had 231)."""
    if ratio <= 1.05 or len(x) < 32: return x
    import numpy as np
    X = np.fft.rfft(np.asarray(x, float))
    keep = max(2, int(len(X) / ratio * 0.92))
    X[keep:] = 0.0
    return np.fft.irfft(X, len(x)).tolist()

def _resample_lin(x, ratio):
    """linear-interp resample by ratio (out_len = len(x)/ratio), anti-aliased."""
    x = _aa(x, ratio)
    n = max(2, int(len(x) / ratio))
    out = []
    for i in range(n):
        sp = i * ratio
        j = int(sp); f = sp - j
        a = x[j]; b = x[j + 1] if j + 1 < len(x) else x[j]
        out.append(a + (b - a) * f)
    return out

def _gm_class(prog, note=0):
    """GM program -> helix spatial class (MOD2GLSL --helix v2 ring policy)."""
    if prog == 128: return 'kick' if note in (35, 36) else 'drum'
    if 32 <= prog <= 39: return 'bass'
    if 48 <= prog <= 54 or 88 <= prog <= 95: return 'pad'
    if 40 <= prog <= 47: return 'strings'
    return 'lead'

def _zone_pcm(sf, p, pre_cap, megabass, pseudo, helix, spatial, s_over=None):
    """pre/loop float lists for ONE sample (the zone's own, or its stereo
    partner) — synth-loop, wrap smoothing and megabass included."""
    inf = p['info']; s = s_over or inf['samp']; sm = sf['smpl']
    dec = 3 if inf['rootHz'] < 110.0 else 2            # bass /3, everything else /2
    if p['drum']: dec = 2
    rate = s['rate'] / dec
    def frames(a, b):
        return [struct.unpack('<h', sm[i*2:i*2+2])[0] / 32768.0 for i in range(a, b)]
    looped = inf['looped'] and s['le'] - s['ls'] >= 8 and s['ls'] > s['start']
    if p['drum']: looped = False                       # kit hits are one-shots
    # ── SYNTH LOOP for unlooped LONG recordings (Salamander-class fonts ship
    #    NO sampleModes: every sample is a ~20 s natural-decay take; without a
    #    loop the bake truncates at pre_cap ≈ 0.1 s -> STACCATO). Take the loop
    #    CONTIGUOUS right after the pre window (level-continuous by
    #    construction), period-locked to the zone root, seam-tuned by
    #    correlation, and bake the recording's own measured decay rate into
    #    the envelope (sustain -> 0) so the note rings down like the take.
    env_over = {}; _synth_loop = False
    if (not looped) and (not p['drum']) and s['end'] - s['start'] > int(pre_cap * dec * 1.6):
        import math as _m
        T = s['rate'] / max(inf['rootHz'], 20.0)
        k = max(1, int(_m.ceil(512.0 * dec / T)))
        L0 = k * T
        s0 = s['start'] + pre_cap * dec
        W = max(64, int(min(4 * T, L0 / 4)))
        avail = s['end'] - 8 - W
        bestL, bestC = int(round(L0)), -2.0
        for fr in (-0.02, -0.01, -0.005, 0.0, 0.005, 0.01, 0.02):
            Lc = int(round(L0 * (1.0 + fr)))
            if Lc < 16 or s0 + Lc + W >= avail: continue
            a = frames(s0, s0 + W); bq = frames(s0 + Lc, s0 + Lc + W)
            num = sum(x * y for x, y in zip(a, bq))
            den = _m.sqrt((sum(x * x for x in a) * sum(y * y for y in bq)) + 1e-24)
            c = num / (den + 1e-12)
            if c > bestC: bestL, bestC = Lc, c
        if s0 + bestL + W < avail:
            looped = True; _synth_loop = True
            s = dict(s, ls=s0, le=s0 + bestL)
            # natural decay: RMS now vs RMS ~1.5 s later -> rate per second
            D = int(min(1.5 * s['rate'], (s['end'] - s0 - bestL - W) * 0.8))
            if D > s['rate'] // 4:
                def _rms(v): return (sum(x * x for x in v) / max(len(v), 1)) ** 0.5
                r1 = _rms(frames(s0, s0 + min(bestL, 2048)))
                r2 = _rms(frames(s0 + D, s0 + D + min(bestL, 2048)))
                rps = _m.log(max(r1, 1e-6) / max(r2, 1e-6)) / (D / s['rate'])
                env_over = dict(decay=3.0 / max(0.05, min(8.0, rps)), sus=0.0)
    if looped:
        pre_src = frames(s['start'], min(s['ls'], s['start'] + int(pre_cap * dec * 1.05)))
        loop_src = _aa(frames(s['ls'], s['le']), dec)
        # replicate tiny loops before resampling so integer-rounding the length
        # keeps pitch error under ~4 cents, then resample CIRCULARLY (seamless).
        reps = 1
        while len(loop_src) * reps / dec < 512 and reps < 96: reps += 1   # <=2-cent loop quantization
        ll_out = max(8, round(len(loop_src) * reps / dec))
        ratio = (len(loop_src) * reps) / ll_out
        big = loop_src * (reps + 1)                    # +1 cycle of lookahead for interp
        loop = [big[int(i * ratio)] + (big[int(i * ratio) + 1] - big[int(i * ratio)]) *
                (i * ratio - int(i * ratio)) for i in range(ll_out)]
        pre = _resample_lin(pre_src, dec) if pre_src else []
        # rough NATIVE wraps (some GM-font loops click at the seam): land the
        # loop tail on the loop's TRUE predecessor from the recording. Gated
        # to spatial-chain builds so plain/certified banks stay byte-identical
        if (megabass or helix > 0 or (spatial and pseudo)) and len(loop) > 64:
            Js = int(min(len(loop) // 2, max(32, 0.008 * rate)))
            src_a = s['ls'] - int(Js * dec)
            if Js > 8 and src_a > s['start']:
                pred = _resample_lin(frames(src_a, s['ls']), dec)
                if len(pred) >= Js:
                    pred = pred[-Js:]
                    for i in range(Js):
                        t = (i + 1.0) / Js
                        loop[-Js + i] = loop[-Js + i] * (1.0 - t) + pred[i] * t
        # DISTANT native loop (loop point deep in the decayed take): the
        # natural level restore CLIFFS the note at loop entry (32Mb piano:
        # lg 0.116 = -15 dB at 0.12 s = "staccato"). Bridge the loop to the
        # pre-end level and bake the SKIPPED natural decay into the envelope
        # — the same cure the synth-loop path already has.
        if (not _synth_loop) and pre:
            _gap = s['ls'] - (s['start'] + int(pre_cap * dec * 1.05))
            if _gap > int(0.15 * s['rate']):
                import math as _m2
                def _rms2(v): return (sum(x * x for x in v) / max(len(v), 1)) ** 0.5
                _pe = s['start'] + int(pre_cap * dec)
                _r1 = _rms2(frames(max(s['start'], _pe - 1024), _pe))
                _r2 = _rms2(frames(s['ls'], min(s['le'], s['ls'] + 1024)))
                if _r1 > 1e-4 and _r2 > 1e-5:
                    _br = min(8.0, _r1 / _r2)
                    loop = [v * _br for v in loop]
                    _dts = max(_gap / s['rate'], 0.05)
                    _rs = max(0.05, min(8.0, _m2.log(_r1 / _r2) / _dts))
                    env_over = dict(decay=3.0 / _rs, sus=0.0)
    else:
        end = min(s['end'], s['start'] + int(pre_cap * dec))
        pre = _resample_lin(frames(s['start'], end), dec)
        loop = []
    if len(pre) > pre_cap: pre = pre[:pre_cap]
    if not pre and not loop: return None
    # ── initialFilterFc (gen 8): the font's per-zone LOWPASS, applied at bake
    #    time (12 dB/oct zero-phase; pre with loop context, loop circular).
    #    Ignoring it played every zone raw-bright — SC-55 kits filter their
    #    kick/snare hard, which is why FluidSynth thumps where we clicked.
    _fc = inf.get('fcHz', 20000.0)
    if _fc < rate * 0.45 and len(pre) + len(loop) >= 32:
        import numpy as _np
        def _lp(x, circ):
            if not len(x): return x
            n = len(x) if circ else int(2 ** _np.ceil(_np.log2(len(x) + 64)))
            X = _np.fft.rfft(x, n)
            fr = _np.fft.rfftfreq(n, 1.0 / rate)
            X *= 1.0 / (1.0 + (fr / _fc) ** 2)
            return _np.fft.irfft(X, n)[:len(x)].tolist()
        if loop:
            K = max(2, int(_np.ceil(1024.0 / len(loop))))
            tl = _np.tile(loop, K)
            X = _np.fft.rfft(tl)
            fr = _np.fft.rfftfreq(len(tl), 1.0 / rate)
            X *= 1.0 / (1.0 + (fr / _fc) ** 2)
            lp_loop = _np.fft.irfft(X, len(tl))[:len(loop)].tolist()
            cat = _np.asarray(pre + loop, float)
            n2 = int(2 ** _np.ceil(_np.log2(len(cat) + 64)))
            X2 = _np.fft.rfft(cat, n2)
            fr2 = _np.fft.rfftfreq(n2, 1.0 / rate)
            X2 *= 1.0 / (1.0 + (fr2 / _fc) ** 2)
            pre = _np.fft.irfft(X2, n2)[:len(pre)].tolist()
            loop = lp_loop
        else:
            pre = _lp(pre, False)
    if loop and _synth_loop and pre:
        # a searched loop's wrap seam can stay rough on inharmonic content;
        # loop[0]'s true predecessor is the END OF PRE (contiguous take), so
        # land the loop tail there — wrap becomes as smooth as the source
        from pseudo_bake import junction_xfade
        loop = junction_xfade(loop, pre, rate)
    # ── MegaBass (MOD2GLSL bake, saturator = Surrealizer maxxbass CUBIC soft
    #    clip — NO tanh, per user): 1-pole LP extract -> cubic saturation
    #    (harmonics) -> add back -> renormalize to input peak. Bass zones only
    #    (root < 200 Hz, not drums); the loop is processed circularly.
    if megabass and not p['drum'] and inf['rootHz'] < 200.0:
        import math as _m
        _fc = max(70.0, 1.3 * inf['rootHz'])
        _al = _m.exp(-2.0 * _m.pi * _fc / max(rate, 1000.0))
        _bl = 1.0 - _al
        def _cubic(u):                       # maxxbass softSaturate
            c = min(abs(u), 1.5)
            return (1.0 if u >= 0 else -1.0) * (c - c*c*c/6.75)
        def _mb(x, circular):
            if len(x) < 16: return x
            src = (x + x + x) if circular else (x + x)   # settle passes
            z = 0.0; lp = []
            for xi in src: z = _bl*xi + _al*z; lp.append(z)
            lp = lp[-len(x):]
            pk = max(abs(v) for v in x) or 1e-5
            g = 0.6 * 1.6                                # depth 60
            out = [xi + _cubic(l*g/(pk*0.6))*(pk*0.6) for xi, l in zip(x, lp)]
            pk2 = max(abs(v) for v in out) or 1e-5
            if pk2 > pk: out = [v*pk/pk2 for v in out]
            return out
        pre  = _mb(pre, False) if pre else pre
        loop = _mb(loop, True) if loop else loop
    return pre, loop, rate, env_over, _synth_loop

def _bake_zone(sf, p, pre_cap, megabass=False, pseudo=0, helix=0.0, spatial=False):
    """One zone → dict(bytes=[int8...], pre, ll, rateHz, rootHz, env..., peak).
    Spatial builds: a TRUE L/R pair in the font bakes as REAL stereo and
    --pseudo leaves it intact; pseudo only widens genuinely MONO zones.
    Stereo bytes are interleaved L,R — sample i lives at bytes 2i / 2i+1."""
    inf = p['info']
    sL, sR = inf['samp'], inf.get('samp2')
    if sR is not None and sL.get('type') == 2:
        sL, sR = sR, sL                    # zone referenced the RIGHT of the pair
    r = _zone_pcm(sf, p, pre_cap, megabass, pseudo, helix, spatial, sL)
    if r is None: return None
    pre, loop, rate, env_over, _synth = r
    _st4 = None; _true_st = 0
    if spatial and sR is not None and not p['drum']:
        r2 = _zone_pcm(sf, p, pre_cap, megabass, pseudo, helix, spatial, sR)
        if r2 is not None and len(r2[0]) == len(pre) and len(r2[1]) == len(loop):
            _st4 = (list(pre), list(r2[0]), list(loop), list(r2[1]))
            _true_st = 1
    if _st4 is None and spatial and pseudo and not p['drum']:
        from pseudo_bake import pseudo_pair
        _st4 = pseudo_pair(pre, loop, rate, pseudo)
    if helix > 0:
        from helix_bake import helix_zone
        cls = _gm_class(128 if p['drum'] else p['prog'], p.get('lo', 0))
        fc_mono = cls in ('kick', 'bass', 'drum') and _st4 is None
        if spatial or fc_mono:
            out = helix_zone(pre, loop, rate, cls, helix,
                             pre_cap if not p['drum'] else 1600, stereo_in=_st4)
            if len(out) == 2:
                pre, loop = out                        # FC: mono in, mono out
            else:
                _st4 = out
    _chained = megabass or helix > 0 or _st4 is not None
    if _st4 is not None:
        pL, pR, lL, lR = _st4
        if lL and _chained:
            from pseudo_bake import junction_xfade
            if _synth:
                # synth loop: megabass/pseudo/helix re-broke the seam AFTER the
                # early wrap blend — heal it LAST: loop tail lands on the
                # PROCESSED pre tail (loop[0] is pre's contiguous continuation,
                # so this fixes the 34 ms wrap AND the entry in one move)
                lL = junction_xfade(lL, pL, rate); lR = junction_xfade(lR, pR, rate)
            else:
                pL = junction_xfade(pL, lL, rate); pR = junction_xfade(pR, lR, rate)
        peak = max(1e-5, max(abs(v) for v in pL + pR + lL + lR))
        if lL:
            lpk = max(1e-5, max(abs(v) for v in lL + lR))
            Ln = [v / peak for v in pL] + [v / lpk for v in lL]
            Rn = [v / peak for v in pR] + [v / lpk for v in lR]
            lg = lpk / peak
        else:
            Ln = [v / peak for v in pL]; Rn = [v / peak for v in pR]; lg = 1.0
        by = []
        for l, r in zip(Ln, Rn):
            by.append(max(-127, min(127, round(l * 118.0))))
            by.append(max(-127, min(127, round(r * 118.0))))
        return dict(by=by, pre=len(pL), ll=len(lL), rate=rate, root=inf['rootHz'],
                    gain=peak * inf['atten'], lg=lg, attack=min(inf['attack'], 0.5),
                    sus=env_over.get('sus', inf['sus']),
                    decay=env_over.get('decay', inf['decay']),
                    release=min(inf['release'], 8.0), st=1, tst=_true_st)
    if loop and _chained:
        from pseudo_bake import junction_xfade
        if _synth:
            loop = junction_xfade(loop, pre, rate)
        else:
            pre = junction_xfade(pre, loop, rate)
    data = pre + loop
    peak = max(1e-5, max(abs(v) for v in data))
    if loop:
        lpk = max(1e-5, max(abs(v) for v in loop))
        loop_n = [v / lpk for v in loop]               # loop full-scale, restored by lgain
        pre_n  = [v / peak for v in pre]
        lg = lpk / peak
        data = pre_n + loop_n
    else:
        data = [v / peak for v in data]; lg = 1.0
    by = [max(-127, min(127, round(v * 118.0))) for v in data]
    return dict(by=by, pre=len(pre), ll=len(loop), rate=rate, root=inf['rootHz'],
                gain=peak * inf['atten'], lg=lg, attack=min(inf['attack'], 0.5),
                sus=env_over.get('sus', inf['sus']),
                decay=env_over.get('decay', inf['decay']),
                release=min(inf['release'], 8.0))


# sfVoice bodies — mono, and the --pseudo interleaved-stereo variant
_SFVOICE_MONO = r"""vec2 sfVoice(int z, float f, float age, float held, float vel){
    vec4 A = sfA[z], B = sfB[z], C = sfC[z];
    float sp  = age * B.x * (f / A.x);              // bake-rate sample position
    float pre = A.z, ll = A.w;
    float smp;
    if(ll < 0.5){
        if(sp >= pre - 1.0) return vec2(0.0);
        smp = mix(sfpcm(uint(A.y) + uint(sp)), sfpcm(uint(A.y) + uint(sp) + 1u), fract(sp));
        smp *= 1.0 - smoothstep(0.75, 1.0, sp/pre); // one-shot end fade
    }else{
        // entry pre→loop is contiguous source data; the wrap seam is the sf2's own loop
        float spl = (sp < pre) ? sp : pre + mod(sp - pre, ll);
        float sp1 = spl + 1.0;
        if(sp1 >= pre + ll) sp1 -= ll;              // wrap-aware 2nd tap (piano6 lesson)
        float t0 = sfpcm(uint(A.y) + uint(spl)), t1 = sfpcm(uint(A.y) + uint(sp1));
        if(spl < pre && sp1 >= pre) t1 *= C.y;      // straddle tap: full-scale loop
        smp = mix(t0, t1, fract(spl));
        if(sp >= pre) smp *= C.y;                   // loop level restore (baked full-scale)
    }
    float env = min(age / C.w, 1.0);                // attack
    env *= mix(C.x, 1.0, exp(-age * B.w));          // decay toward sustain
    if(age > held){                                 // release: C1 corner —
        float rr = age - held;                      // zero initial slope, full
        env *= exp(-rr * min(rr/0.03, 1.0) * B.z);  // rate after 30 ms (the
    }                                               // hard corner CLICKED)
    return vec2(B.y * smp * env * (0.35 + 0.65*vel));
}"""

_SFVOICE_ST = r"""vec2 sfVoice(int z, float f, float age, float held, float vel){
    vec4 A = sfA[z], B = sfB[z], C = sfC[z];
    float sp  = age * B.x * (f / A.x);              // bake-rate sample position
    float pre = A.z, ll = A.w;
    bool st = C.z > 0.5;                            // zone baked stereo (bytes L,R interleaved)
    vec2 smp;
    if(ll < 0.5){
        if(sp >= pre - 1.0) return vec2(0.0);
        uint b = uint(A.y) + (st ? 2u*uint(sp) : uint(sp));
        smp = st ? mix(vec2(sfpcm(b), sfpcm(b+1u)), vec2(sfpcm(b+2u), sfpcm(b+3u)), fract(sp))
                 : vec2(mix(sfpcm(b), sfpcm(b+1u), fract(sp)));
        smp *= 1.0 - smoothstep(0.75, 1.0, sp/pre); // one-shot end fade
    }else{
        // entry pre→loop is contiguous source data; the wrap seam is the sf2's own loop
        float spl = (sp < pre) ? sp : pre + mod(sp - pre, ll);
        float sp1 = spl + 1.0;
        if(sp1 >= pre + ll) sp1 -= ll;              // wrap-aware 2nd tap (piano6 lesson)
        uint b0 = uint(A.y) + (st ? 2u*uint(spl) : uint(spl));
        uint b1 = uint(A.y) + (st ? 2u*uint(sp1) : uint(sp1));
        vec2 t0 = st ? vec2(sfpcm(b0), sfpcm(b0+1u)) : vec2(sfpcm(b0));
        vec2 t1 = st ? vec2(sfpcm(b1), sfpcm(b1+1u)) : vec2(sfpcm(b1));
        if(spl < pre && sp1 >= pre) t1 *= C.y;      // straddle tap lands in the
        smp = mix(t0, t1, fract(spl));              // FULL-SCALE loop: unscaled it
        if(sp >= pre) smp *= C.y;                   // spiked 1/lg x at EVERY loop
                                                    // entry (the bass clicks)
    }
    float env = min(age / C.w, 1.0);                // attack
    env *= mix(C.x, 1.0, exp(-age * B.w));          // decay toward sustain
    if(age > held){                                 // release: C1 corner —
        float rr = age - held;                      // zero initial slope, full
        env *= exp(-rr * min(rr/0.03, 1.0) * B.z);  // rate after 30 ms (the
    }                                               // hard corner CLICKED)
    return B.y * smp * env * (0.35 + 0.65*vel);
}"""

def bake_sf2(sf_path, raw_notes, reserve_vec4=1408, pre_cap=2600, melodic='weak', megabass=False, pseudo=0, helix=0.0):
    """→ (glsl_text, report_lines). glsl_text = '' if nothing baked.
    reserve_vec4 bounds blob+tables (16 bytes PCM per vec4 + table overhead)."""
    sf = parse_sf2(sf_path)
    use = _usage(raw_notes)
    picks = _pick_zones(sf, use, melodic=melodic)
    budget_bytes = max(0, (reserve_vec4 - 64) * 16)    # ~64 vec4 headroom for tables
    zones, total = [], 0
    drum_bytes, drum_cap = 0, int(budget_bytes * 0.58)  # kit bakes FIRST (the FM
    # fallback kit's instant attacks are the proven click source) but CAPPED —
    # a 16-note kit must not evict the bass/melodic zones; overflow hits fall
    # to the now attack-ramped FM kit
    for p in picks:
        if len(zones) >= 48: break
        z = _bake_zone(sf, p, pre_cap if not p['drum'] else 1600, megabass, 0, helix)
        if z is None: continue
        if p['drum'] and drum_bytes + len(z['by']) > drum_cap:
            continue
        if total + len(z['by']) > budget_bytes:
            continue                                    # try smaller later picks
        z.update(prog=p['prog'], lo=p['lo'], hi=p['hi'], drum=p['drum'], _p=p,
                 dpan=p.get('dpan', 0.0))
        zones.append(z); total += len(z['by'])
        if p['drum']: drum_bytes += len(z['by'])
    if pseudo or helix > 0:
        # --pseudo/--helix: the bank above is EXACTLY the certified mono bank
        # (plus mono FC-helix on drums/bass). Upgrade zones to stereo in usage
        # order; pay for each upgrade out of budget slack first, then by
        # shedding TAIL zones (never a drum, never a program's only zone,
        # never anything above the candidate). Saturated songs trade their
        # least-used multisample zones for width on the top instruments;
        # roomy songs shed nothing.
        def _sole(q):
            return sum(1 for w in zones if w['prog'] == q['prog']) < 2
        for z in list(zones):
            if z not in zones or z['drum'] or z.get('st'): continue
            zs = _bake_zone(sf, z['_p'], pre_cap, megabass, pseudo, helix, True)
            if zs is None or not zs.get('st'): continue
            cost = len(zs['by']) - len(z['by'])
            while total + cost > budget_bytes:
                zi = zones.index(z)
                tail = next((q for i, q in reversed(list(enumerate(zones)))
                             if i > zi and not q['drum'] and not q.get('st')
                             and not _sole(q)), None)
                if tail is None: break
                zones.remove(tail); total -= len(tail['by'])
            if total + cost > budget_bytes: continue
            zs.update(prog=z['prog'], lo=z['lo'], hi=z['hi'], drum=z['drum'])
            zones[zones.index(z)] = zs; total += cost
    for z in zones: z.pop('_p', None)
    if not zones: return "", ["!! --sf: nothing baked (no matching presets?)"]

    # normalize gains relative (peak-normalized bytes carry gain back)
    gmax = max(z['gain'] for z in zones)
    for z in zones: z['g'] = z['gain'] / gmax

    # ── emit GLSL ──
    blob = []
    for z in zones:
        z['startByte'] = len(blob); blob.extend(z['by'])
    while len(blob) % 16: blob.append(0)
    words = []
    for i in range(0, len(blob), 4):
        b = [(blob[i+j] + 128) & 0xFF for j in range(4)]
        words.append(b[0] | (b[1] << 8) | (b[2] << 16) | (b[3] << 24))
    v4 = ["uvec4(%uu,%uu,%uu,%uu)" % tuple(words[i:i+4]) for i in range(0, len(words), 4)]
    NZ = len(zones)
    zk = [(z['prog'] & 0xFF) | (z['lo'] << 8) | (z['hi'] << 16) for z in zones]
    while len(zk) % 4: zk.append(0xFFFFFFFF)
    zk4 = ["uvec4(%uu,%uu,%uu,%uu)" % tuple(zk[i:i+4]) for i in range(0, len(zk), 4)]
    def v4row(z):
        A = "vec4(%.4f,%d.0,%d.0,%d.0)" % (z['root'], z['startByte'], z['pre'], z['ll'])
        rel = 6.9 / max(z['release'], 0.02)
        dcr = 3.0 / max(z['decay'], 0.05)
        B = "vec4(%.1f,%.4f,%.3f,%.3f)" % (z['rate'], z['g'], rel, dcr)
        C = "vec4(%.4f,%.4f,%.3f,%.4f)" % (max(z['sus'], 0.0), z['lg'],
                                           (z.get('dpan', 0.0) if z.get('drum')
                                            else float(z.get('st', 0))),
                                           max(z['attack'], 0.002))
        return A, B, C
    rows = [v4row(z) for z in zones]
    g = []
    g.append("// ── SF BANK: real soundfont samples for THIS song (sf2_bake.py) ──")
    g.append("// %d zones, %d bytes PCM. [pre | loop] per zone, piano6 pack/fetch model." % (NZ, total))
    g.append("#define SF_BANK 1")
    g.append("const uvec4 sfw0[%d] = uvec4[%d](%s);" % (len(v4), len(v4), ",".join(v4)))
    g.append("""float sfpcm(uint i){
    uint w = sfw0[i>>4u][int((i>>2u)&3u)];
    return (float((w >> (8u*(i&3u))) & 0xFFu) - 128.0)/127.0;
}""")
    g.append("const int SF_NZ = %d;" % NZ)
    g.append("const uvec4 sfZk[%d] = uvec4[%d](%s);" % (len(zk4), len(zk4), ",".join(zk4)))
    for nm, idx in (("sfA", 0), ("sfB", 1), ("sfC", 2)):
        g.append("const vec4 %s[%d] = vec4[%d](%s);" % (nm, NZ, NZ, ",".join(r[idx] for r in rows)))
    if pseudo or helix > 0:
        g.append("// spatial bank: stereo zones INTERLEAVED L,R (2 bytes/sample), C.z flags")
    g.append("""int sfZone(uint prog, float k){
    int nk = int(k + 0.5);
    for(int i = 0; i < (iChannelResolution[0].x < 0.0 ? 99999 : SF_NZ); i++){
        uint z = sfZk[i>>2][i&3];
        if((z & 0xFFu) == prog && nk >= int((z>>8)&0xFFu) && nk <= int((z>>16)&0xFFu)) return i;
    }
    return -1;
}
""")
    g.append((_SFVOICE_ST if (pseudo or helix > 0) else _SFVOICE_MONO) + """
vec2 sfDrum(int z, float a, float vel){
    vec4 A = sfA[z], B = sfB[z];
    float sp = a * B.x;
    if(sp >= A.z - 1.0) return vec2(0.0);
    float smp = mix(sfpcm(uint(A.y) + uint(sp)), sfpcm(uint(A.y) + uint(sp) + 1u), fract(sp));
    smp *= 1.0 - smoothstep(0.85, 1.0, sp/A.z);
    float pan = sfC[z].z * 0.6;                     // MOD-style kit placement
    return B.y * smp * (0.25 + 0.75*vel) * vec2(1.0 - pan, 1.0 + pan);
}""")
    glsl = "\n".join(g) + "\n"

    rep = []
    per = {}
    for z in zones:
        k = z['prog']; per.setdefault(k, [0, 0]); per[k][0] += 1; per[k][1] += len(z['by'])
    for pg in sorted(per):
        nm = "Drums" if pg == 128 else "prog %d" % pg
        rep.append("  SF %-9s %d zone%s %5.1f KB" % (nm, per[pg][0],
                   "s" if per[pg][0] > 1 else " ", per[pg][1] / 1024.0))
    fell = [p for p in use if p not in per]
    if fell:
        tag = "FM voices (--hybrid)" if melodic != 'all' else "FM fallback"
        rep.append("  %s: %s" % (tag, ", ".join(
            "Drums" if p == 128 else str(p) for p in sorted(fell))))
    nst = sum(1 for z in zones if z.get('st'))
    ntru = sum(1 for z in zones if z.get('tst'))
    if (pseudo or helix > 0) and nst == 0:
        rep.append("  !! --pseudo/--helix: bank budget full, no zone upgraded to stereo"
                   " — raise --sf-kb (trades melody length) or lower --time")
    rep.insert(0, "  SF bank: %d zones%s, %.1f KB PCM (%s)" %
               (NZ, (", %d stereo (%d true pairs)" % (nst, ntru))
                    if (pseudo or helix > 0) else "",
                total / 1024.0, sf_path.rsplit('/', 1)[-1]))
    return glsl, rep

def dump_samples(sf_path, outdir):
    """--samples: every shdr sample as <NNN>_<name>_r<rootkey>.wav (native rate,
    mono 16-bit) so zones can be auditioned and referenced by number."""
    import os, wave, struct as st
    d = open(sf_path, 'rb').read()
    pos = {}
    for cid, off, sz in _chunks(d, 12, len(d)):
        if cid == 'LIST':
            for c2, o2, s2 in _chunks(d, off + 4, off + sz):
                pos[c2] = (o2, s2)
    so, ss = pos['smpl']
    o, s = pos['shdr']
    n = s // 46 - 1
    os.makedirs(outdir, exist_ok=True)
    wrote = 0
    for i in range(n):
        r = d[o+i*46:o+(i+1)*46]
        name = r[:20].split(b'\0')[0].decode('latin1', 'replace')
        name = ''.join(c if c.isalnum() or c in '-_' else '_' for c in name)
        st_, en, ls, le, sr, pitch, corr = st.unpack('<IIIIIBb', r[20:42])
        if en <= st_: continue
        pcm = d[so + st_*2 : so + en*2]
        w = wave.open(os.path.join(outdir, "%03d_%s_r%d.wav" % (i, name, pitch)), 'wb')
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes(pcm); w.close()
        wrote += 1
    return wrote
