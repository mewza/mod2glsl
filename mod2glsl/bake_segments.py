"""
bake_segments.py — S3M/XM/MOD → VoiceSegment timeline baker for the --png
"segment player" path.

The ShaderToy Sound tab's `tlGetOutput(T)` (the format-agnostic segment reader
emitted by mod_player.py) plays back a sorted list of *pieces*, each a span of
ticks where one voice plays one sample at a (linearly interpolated) frequency,
volume and (constant) pan. This module turns mikit_engine's accurate per-tick
VoiceSegments into that packed array — replacing the heavy per-sample
getChannelOutput engine replay in the Sound shader (≈91% less Sound compile).

Encoding = adaptive piecewise-linear ("interpolation points"): a note is split
into linear pieces only where vol/freq/pan actually bends, via an O(n) feasible-
slope *cone* fit with a hard absolute error bound. Constant/linear regions stay
one piece; tremolo / vol-envelopes / portamento get just enough breakpoints.

Bit layout consumed by tlGetOutput (must match exactly):
    tlSegI[i] (ivec4):
        .x = start_tick(16) | duration(16)
        .y = samp_pos(22)   | sample_idx(7) [bit 22..28]
        .z = floatBitsToInt(freq_hz)
        .w = vol(8) | pan(8)<<8 | slide_idx(16)<<16
    tlLoop[sample_idx] (ivec4): (loop_start, loop_end, loop_type, 0)
    tlSlide[k] (ivec4): two (freq_mul, vol_delta) pairs as floatBitsToInt:
        pair 2k   -> (.x,.y) ; pair 2k+1 -> (.z,.w)
        a piece's slide_idx is (pair_index + 1); 0 means "no slide".
"""
import math
import struct

# Near-transparent defaults (measured on pod.s3m: ~0.1 dB vol, ~7 cents freq,
# ~24k pieces / 373 KB). Piece count is nearly flat vs tolerance, so we spend
# the bits on fidelity.
VOL_TOL_DEFAULT  = 0.015   # absolute volume (0..1)
LOGF_TOL_DEFAULT = 0.004   # natural-log frequency (≈ ±7 cents)
# Env overrides (piece-coalescer tuning experiments — chord beating shows up
# when stacked voices quantize to opposite tolerance edges):
import os as _os
VOL_TOL_DEFAULT  = float(_os.environ.get('SEG_VOL_TOL',  VOL_TOL_DEFAULT))
LOGF_TOL_DEFAULT = float(_os.environ.get('SEG_LOGF_TOL', LOGF_TOL_DEFAULT))
PAN_TOL_DEFAULT  = 0.04    # absolute pan (0..1); pan is piecewise-constant


def _f2i(f):
    """float -> its int bit pattern (for intBitsToFloat in GLSL)."""
    return struct.unpack('<i', struct.pack('<f', float(f)))[0]


def _i32(v):
    """wrap to signed 32-bit (GLSL ivec4 ints are signed)."""
    v &= 0xFFFFFFFF
    return v - 0x100000000 if v & 0x80000000 else v


def coalesce_voice(ts, vol_tol=VOL_TOL_DEFAULT, logf_tol=LOGF_TOL_DEFAULT,
                   pan_tol=PAN_TOL_DEFAULT):
    """
    Coalesce one VoiceSegment's per-tick states into piecewise-linear pieces.

    ts: list of tuples (abs_tick, freq_hz, vol_f, pan_f, samp_pos, ...).
    Returns list of pieces: (start_tick, end_tick, freq0, vol0, pan0, samp_pos0,
                             freq_mul, vol_delta)
    with freq_mul^dt and vol0+vol_delta*dt reconstructing freq/vol at tick dt,
    guaranteed within (logf_tol, vol_tol) of every state in the piece.
    """
    n = len(ts)
    pieces = []
    i = 0
    while i < n:
        t0, f0, v0, p0, pos0 = ts[i][:5]
        lf0 = math.log(f0) if f0 > 0 else 0.0
        # feasible-slope cones (intersection of per-point constraints)
        vmin, vmax = -1e18, 1e18
        fmin, fmax = -1e18, 1e18
        last = i
        j = i + 1
        while j < n:
            tj, fj, vj, pj = ts[j][:4]
            dt = tj - t0
            if dt <= 0:
                j += 1
                continue
            if abs(pj - p0) > pan_tol:
                break  # pan is piecewise-constant → force a new piece
            # RELATIVE volume tolerance in quiet passages: the absolute 0.015 let a
            # piece join step 0.016->0.031 (+94% amplitude!) on ascent's quiet intro —
            # the tick-aligned "clicks like crazy". Piece count is nearly flat vs
            # tolerance, so tightening costs almost nothing.
            _vtj = min(vol_tol, max(0.002, 0.15 * vj))
            nv0 = max(vmin, (vj - _vtj - v0) / dt)
            nv1 = min(vmax, (vj + _vtj - v0) / dt)
            lfj = math.log(fj) if fj > 0 else lf0
            nf0 = max(fmin, (lfj - logf_tol - lf0) / dt)
            nf1 = min(fmax, (lfj + logf_tol - lf0) / dt)
            if nv0 > nv1 or nf0 > nf1:
                break  # cone empty → cannot extend this piece
            vmin, vmax, fmin, fmax = nv0, nv1, nf0, nf1
            last = j
            j += 1
        # pick a slope from INSIDE the cone → bounded reconstruction error
        te, fe, ve = ts[last][:3]
        dt = te - t0
        if dt > 0:
            vdelta = min(max((ve - v0) / dt, vmin), vmax)
            lfslope = (math.log(fe) - lf0) / dt if fe > 0 else 0.0
            freq_mul = math.exp(min(max(lfslope, fmin), fmax))
        else:
            vdelta = 0.0
            freq_mul = 1.0
        # piece covers [t0, next anchor tick) — no gaps, no overlap.
        # VOICE-FINAL piece: sustain one NATIVE tick past the last anchor, not
        # one VIRTUAL tick. Since the wall-clock remap (tick_seconds×TPS) the
        # anchors arrive in 100 Hz virtual ticks, where a native tick spans
        # 250/BPM of them (1.92 @ BPM130) — the old "+1" cut the last tick of
        # EVERY note to 10 ms (52% @ 130), a systematic early cutoff on every
        # one-shot in the mix (introspect: env-corr 0.678→0.714 fixing this).
        if last + 1 < n:
            end_tick = ts[last + 1][0]
        else:
            _hn = (te - ts[last - 1][0]) if last > 0 else \
                  ((ts[1][0] - ts[0][0]) if n > 1 else 1.0)
            end_tick = te + (_hn if _hn > 0 else 1.0)
        pieces.append((t0, end_tick, f0, v0, p0, pos0, freq_mul, vdelta))
        i = last + 1 if last > i else i + 1
    return pieces


def build_timeline_glsl(player, segments, ticks_per_sec, *,
                        n_samples=None, tick_seconds=None, quiet=True, **tol):
    """
    Bake VoiceSegments → packed timeline GLSL string (tlSegI/tlLoop/tlSlide +
    TL_NUM_SEGS / TL_TICKS_PER_SEC), ready to inject into the Sound tab in front
    of tlGetOutput. `segments` is player.run()'s output; `n_samples` sizes the
    per-sample loop table (defaults to max referenced sample index + 1).

    Returns (glsl_str, stats_dict).
    """
    # 1. Coalesce every voice into pieces.
    pieces = []          # (start, end, f0, v0, p0, pos0, fmul, vdelta, sample_idx)
    loop_of = {}         # sample_idx -> (loop_start, loop_end, loop_type)
    max_smp = 0
    for seg in segments:
        if not seg.tick_states:
            continue
        smi = int(seg.sample_idx)
        if smi < 0:
            continue
        max_smp = max(max_smp, smi)
        if smi not in loop_of:
            loop_of[smi] = (int(seg.loop_start), int(seg.loop_end),
                            int(seg.loop_type))
        # Variable-tempo: remap abs_tick → uniform virtual ticks (wall-seconds ×
        # ticks_per_sec) so the constant-tps reader stays in sync. For constant
        # tempo this is the identity (virtual_tick == abs_tick), so pod et al. are
        # byte-for-byte unchanged.
        ts = seg.tick_states
        if tick_seconds is not None:
            _n = len(tick_seconds) - 1
            ts = [(tick_seconds[min(int(s[0]), _n)] * ticks_per_sec,) + tuple(s[1:])
                  for s in ts]
        # Mark the FIRST piece of each note (sample restart → ramp in) and the
        # LAST (note end → ramp out) for the no-click ramp. (Piece-to-piece joins
        # inside a note are continuous in the reader's fpos = pos0 + dt*freq, so
        # they need no ramp; the dominant late-song clicks were float32 timing
        # jitter, fixed by the integer-sample reader, not piece boundaries.)
        vps = coalesce_voice(ts, **tol)
        _ch = int(getattr(seg, 'channel', 0)) & 0x1F   # for per-track SOLO
        # De-click cross-fade flags. The reader plays each piece from mikit's true
        # samp_pos (pos0), advancing by fpos = pos0 + dt*freq. For steady/vol-slide
        # pieces (fmul==1) that lands EXACTLY on the next piece's pos0 → continuous.
        # But mikit's per-tick frequency for vibrato / portamento is NOT the clean
        # exponential the piece model fits, so on pitch-slide joins the reader's end
        # position snaps to the next pos0 by tens–hundreds of samples → a click at
        # the vibrato rate. Neither a linear nor an integral position model tracks it
        # (measured: mean 457-sample error either way). So instead flag the joins
        # that actually snap and let the reader CROSS-FADE them (piece j fades out
        # while j+1 fades in) — the snap is blended over ~1 ms, inaudible, and gentle
        # joins (fmul==1) stay hard-cut so nothing is smeared or tremolo'd.
        _ls, _le, _lt = loop_of[smi]
        _looping = (_lt > 0 and _le > _ls)
        _span = float(_le - _ls) if _looping else 0.0
        _n = len(vps)
        _snap = [False] * _n       # join k→k+1 is a genuine position snap (re-trigger/offset)
        # POSITION CHAINING (the click killer): the reader re-anchoring fpos to each
        # piece's mikit pos0 SNAPPED the phase at ~every join (1669 snapping joins on
        # ascent = "clicks like crazy"; crossfading two phases of a bright sample at
        # high ratio = an HF splash per join). Instead REWRITE pos0 so each piece
        # starts exactly where the READER'S OWN model ends the previous one → fpos is
        # continuous BY CONSTRUCTION, no snap, no fade needed. Looped samples absorb
        # the model-vs-mikit drift as inaudible loop phase; one-shots chain only while
        # the drift stays small (a real re-trigger/offset keeps its snap + fade).
        vps = [list(p) for p in vps]
        # GRID SNAP + PHASE COMPENSATION (the chord-window env-corr killer,
        # 2026-08-14): the reader plays piece k from round(start)·441 samples,
        # but pos0/v0/f0 were anchored at the UNROUNDED virtual time — every
        # piece rendered its waveform time-shifted by up to ±5 ms (frozen for
        # the piece, re-rolled at the next), scrambling the mix envelope's
        # 10 ms fine structure on dense sustained chords. Per-tick engines
        # (pattern player, MikIT itself) jitter AROUND the true time instead,
        # which is why they score 0.80+ where the bake sat at 0.68. Snap each
        # piece to the integer tick grid FIRST and slide pos0/v0/f0 along the
        # piece's own model to the snapped time: the piece becomes phase-exact
        # on the grid the reader actually plays (introspect 60 s env-corr vs
        # C++ MikIT: mean 0.714→0.822, chords 0.620→0.795). Downstream
        # chaining then mirrors the reader exactly (integer durations).
        for _pc in vps:
            _stq = float(round(_pc[0])); _enq = float(round(_pc[1]))
            _dq = _stq - _pc[0]
            if _dq != 0.0:
                _f0 = _pc[2]; _fm = _pc[6]
                _pc[5] = float(_pc[5]) + _f0 * _dq / ticks_per_sec
                _pc[3] = min(1.0, max(0.0, _pc[3] + _pc[7] * _dq))
                if _fm > 0.0 and abs(_fm - 1.0) > 1e-12:
                    _pc[2] = _f0 * (_fm ** _dq)
                if _looping and _span > 0.0 and _pc[5] >= _le:
                    _pc[5] = _ls + ((_pc[5] - _ls) % _span)
                if _pc[5] < 0.0:
                    _pc[5] = 0.0
            _pc[0] = _stq; _pc[1] = _enq
        # MASTER-GAIN CALIBRATION (the uniform +49% / limiter-crush killer,
        # 2026-08-14): the Sound tab returns softLimit(out × MASTER_GAIN 1.5)
        # — a VLC-loudness match tuned on the PATTERN engine, whose mix sits
        # ~0.71× oracle pre-master. This bake's vol convention is oracle-true
        # (mikit get_final_vol/255 → reader-model RMS 0.989 vs mikIT_player),
        # so unscaled it shipped 1.49× hot and the softLimit 0.85 knee
        # compressed every chord peak (env-corr sank with loudness). Pack the
        # volumes ÷1.5 so softLimit(out×1.5) lands at oracle level exactly.
        _TL_MASTER_COMP = 1.5
        for _pc in vps:
            _pc[3] = _pc[3] / _TL_MASTER_COMP
            _pc[7] = _pc[7] / _TL_MASTER_COMP
        # FREQUENCY CONTINUITY CHAINING (the residual-yodel killer): pieces are
        # half-open [start,end) but the reader PLAYS through end — a slide piece
        # extrapolates one tick past its last fitted anchor (~40 cents at ascent's
        # flute-glide rate), overshooting the glide target then snapping back at
        # the join (measured +29c overshoot-and-return at every glide end = the
        # residual "hla"). Re-solve fmul so each chained piece lands EXACTLY on
        # the next piece's anchor freq: monotone, zero join step by construction.
        # Must run BEFORE position chaining (which consumes fmul).
        for _k in range(_n - 1):
            # 1) tentatively freq-chain this piece onto the next anchor
            _T = vps[_k][1] - vps[_k][0]
            _fa, _fb = vps[_k][2], vps[_k + 1][2]
            _fm_orig = vps[_k][6]
            # Re-solve ONLY pieces that are already SLIDING (fmul != 1): the
            # half-open extrapolation overshoot only exists on slides. Bending a
            # STEADY piece toward the next anchor would turn authored pitch
            # STEPS (arpeggio / tick-stepped porta / vibrato staircases) into
            # unauthored glissandi — that broke skyscraper (2026-07-24).
            if _T > 0 and _fa > 0 and _fb > 0 and abs(_fm_orig - 1.0) > 1e-9:
                vps[_k][6] = (_fb / _fa) ** (1.0 / _T)
            # 2) position-chain with the FINAL fmul (integral model — must
            #    mirror the reader exactly: fpos = sp0 + f0*(fmul^N - 1)/(TPS*ln fmul);
            #    dt*freq(dt) deformed glide pitch by +150 cents = "hla hla")
            _st, _en, _f0, _v0, _p0, _pos0, _fmul, _vd = vps[_k]
            _N = _en - _st
            if abs(_fmul - 1.0) > 1e-9:
                _lnf = math.log(_fmul)
                _reader_end = _pos0 + _f0 * ((_fmul ** _N) - 1.0) / (ticks_per_sec * _lnf)
            else:
                _reader_end = _pos0 + (_N / ticks_per_sec) * _f0
            _disc = _reader_end - vps[_k + 1][5]
            if _looping and _span > 0.0:
                _wrapped = _reader_end
                if _wrapped >= _le:
                    _wrapped = _ls + ((_wrapped - _ls) % _span)
                vps[_k + 1][5] = _wrapped                    # chain: continuous fpos
            elif abs(_disc) < 2048.0:
                vps[_k + 1][5] = min(_reader_end, float(0x3FFFFF))   # chain one-shots on small drift
            else:
                _snap[_k] = True                             # genuine re-trigger/offset
                vps[_k][6] = _fm_orig                        # do not bend pitch into a snap
        # Interior joins are ALWAYS crossfaded by the reader now (universal join
        # crossfade moved INTO tlGetOutput): with positions AND volumes chained,
        # adjacent pieces render nearly identical signals at the boundary, so the
        # 5 ms overlap blend is transparent — and it still masks the genuine
        # snap joins (position re-anchor) and any residual model drift.
        # The rf bits now mark NOTE BOUNDARIES instead (see below): note attacks
        # and note-end cutoffs get a SHORT OpenMPT-class ramp (~1 ms) — a 5 ms
        # ramp there audibly smeared retriggers into "hla"-like diphthongs on
        # ascent's staggered flute echoes, which VLC (1 ms ramps) renders crisp.
        # VOLUME CONTINUITY (the quiet-passage click killer): vol is an 8-BIT byte in
        # the reader, so consecutive anchors step by >=1/255 — at v~0.016 that is a
        # 25% amplitude step per join ("hla hla hla" on ascent's intro; VLC ramps).
        # Override each piece's vdelta so its volume lands EXACTLY on the next
        # piece's QUANTIZED anchor: the envelope becomes connect-the-dots through
        # the byte grid — continuous everywhere, zero steps. Snap joins keep
        # their crossfade instead.
        for _k in range(_n - 1):
            if _snap[_k]:
                continue
            _T = vps[_k][1] - vps[_k][0]
            if _T <= 0:
                continue
            # (2026-08-14: a "keep the fitted slope on authored vol resets" gate
            # was tried here and MEASURED OUT — pod's slide-heavy envelopes rely
            # on this unconditional connect-the-dots as their de-facto envelope
            # tracker (mirror env-corr 0.725→0.644 with any gating), while
            # introspect gains nothing from gating (0.817 vs 0.819). Leave the
            # rewrite unconditional.)
            _q0 = round(vps[_k][3] * 255.0) / 255.0
            _q1 = round(vps[_k + 1][3] * 255.0) / 255.0
            vps[_k] = list(vps[_k][:7]) + [(_q1 - _q0) / _T]   # (lists here — tuple concat crashed the bake and silently fell back to the heavy pattern path)
        vps = [tuple(p) for p in vps]
        for _j, pc in enumerate(vps):
            # rf bit0 = NOTE START (short attack ramp), bit1 = NOTE END (short
            # cutoff ramp). Interior joins carry no flags — the reader crossfades
            # them unconditionally with the wide join window.
            _rf = (1 if _j == 0 else 0) | (2 if _j == _n - 1 else 0)
            pieces.append(pc + (smi, _rf, _ch))

    # 2. Sort by start_tick — tlGetOutput relies on this for its early `break`.
    pieces.sort(key=lambda p: p[0])

    # 3. Deduplicate (freq_mul, vol_delta) slide pairs; idx 0 == no slide.
    slide_map = {}       # (fmul_q, vd_q) -> 1-based pair index
    slide_pairs = []     # list of (fmul, vdelta)

    def slide_index(fmul, vdelta):
        if abs(fmul - 1.0) < 1e-9 and abs(vdelta) < 1e-9:
            return 0
        key = (round(fmul, 7), round(vdelta, 8))
        idx = slide_map.get(key)
        if idx is None:
            slide_pairs.append((fmul, vdelta))
            idx = len(slide_pairs)        # 1-based
            slide_map[key] = idx
        return idx

    # 4. Pack tlSegI.
    seg_strs = []
    n_trunc_dur = 0
    for (st, en, f0, v0, p0, pos0, fmul, vdelta, smi, rflag, chan) in pieces:
        # virtual ticks are floats under variable tempo → round to int for packing
        st = int(round(st)); en = int(round(en))
        dur = max(1, en - st)
        if st > 0xFFFF:
            st = 0xFFFF      # song exceeds 16-bit ticks (shouldn't after trim)
        if dur > 0xFFFF:
            dur = 0xFFFF
            n_trunc_dur += 1
        x = _i32((st & 0xFFFF) | ((dur & 0xFFFF) << 16))
        # .y free bits 29-30 carry the ramp flags (bit29=ramp-in, bit30=ramp-out).
        # Flags now also mark high-discontinuity INTERNAL joins for the de-click
        # cross-fade (see the join analysis in the per-voice loop above).
        y = _i32((max(0, min(0x3FFFFF, int(pos0))) & 0x3FFFFF)
                 | ((smi & 0x7F) << 22) | ((rflag & 3) << 29))
        z = _f2i(f0)
        vol8 = max(0, min(255, int(round(v0 * 255.0))))
        pan8 = max(0, min(255, int(round(p0 * 255.0))))
        # .w = vol(8) | pan(8) | slide_idx(11, bits16-26) | channel(5, bits27-31).
        # slide_idx capped to 11 bits (2048) to free the top 5 for SOLO channel.
        sidx = min(slide_index(fmul, vdelta), 0x7FF) & 0x7FF
        w = _i32(vol8 | (pan8 << 8) | (sidx << 16) | ((chan & 0x1F) << 27))
        seg_strs.append(f"ivec4({x},{y},{z},{w})")
    if not seg_strs:
        seg_strs = ["ivec4(0,0,0,0)"]

    # 5. Pack tlLoop (per sample index).
    n_smp = n_samples if n_samples else (max_smp + 1)
    n_smp = max(1, n_smp)
    loop_strs = []
    for s in range(n_smp):
        ls, le, lt = loop_of.get(s, (0, 0, 0))
        loop_strs.append(f"ivec4({_i32(ls)},{_i32(le)},{_i32(lt)},0)")

    # 6. Pack tlSlide (2 pairs per ivec4).
    slide_strs = []
    for k in range(0, len(slide_pairs), 2):
        a = slide_pairs[k]
        b = slide_pairs[k + 1] if k + 1 < len(slide_pairs) else (1.0, 0.0)
        slide_strs.append(
            f"ivec4({_f2i(a[0])},{_f2i(a[1])},{_f2i(b[0])},{_f2i(b[1])})")
    if not slide_strs:
        slide_strs = ["ivec4(0,0,0,0)"]   # tlSlide[0] never read (slide_idx 0)

    n_seg = len(pieces) if pieces else 1
    glsl = (
        "\n// ── Baked VoiceSegment timeline (segment player; S3M/XM/MOD) ──\n"
        f"const int   TL_NUM_SEGS      = {n_seg};\n"
        f"const float TL_TICKS_PER_SEC = {ticks_per_sec:.6f};\n"
        f"const ivec4 tlSegI[{len(seg_strs)}] = ivec4[](\n  "
        + ",\n  ".join(seg_strs) + ");\n"
        f"const ivec4 tlLoop[{len(loop_strs)}] = ivec4[](\n  "
        + ",\n  ".join(loop_strs) + ");\n"
        f"const ivec4 tlSlide[{len(slide_strs)}] = ivec4[](\n  "
        + ",\n  ".join(slide_strs) + ");\n")

    stats = {
        'num_voice_segs': sum(1 for s in segments if s.tick_states),
        'num_pieces': len(pieces),
        'num_slides': len(slide_pairs),
        'n_samples': n_smp,
        'bytes': (len(seg_strs) + len(loop_strs) + len(slide_strs)) * 16,
        'dur_truncated': n_trunc_dur,
    }
    if not quiet:
        print(f"   🎚️  segment bake: {stats['num_voice_segs']} voices → "
              f"{stats['num_pieces']} pieces, {stats['num_slides']} slides, "
              f"{stats['bytes']/1024:.0f} KB; tps={ticks_per_sec:.3f}")
    return glsl, stats


def bake_from_module(modfile, *, fmt=None, n_samples=None, quiet=True,
                     inst_pan=None, chan_pan=None, sep=None, loop_declick=None,
                     helix_map=None, **tol):
    """
    Convenience: load an S3M/XM/MOD via mikit_engine, run it, and bake the
    timeline GLSL. Returns (glsl_str, stats, ticks_per_sec) or (None, …) if the
    format has no native loader. `n_samples` sizes the per-sample loop table to
    match the GLSL samples[] array (so tlLoop[smIdx] never goes out of range).
    `inst_pan`: optional {sample_idx (0-based): pan 0..64} — overrides the pan of
    every voice segment played with that sample (mod_player --inst-pan; e.g.
    center a hard-panned looped chord regardless of which channel plays it).
    `chan_pan`: optional {channel_idx (0-based): pan 0..64} — overrides that
    channel's DEFAULT pan before the sim runs (mod_player --pan). Authored pan
    effects (8xx / S8x) still apply on top, exactly like a tracker default.
    """
    import mikit_engine as me
    fmt = (fmt or modfile.rsplit('.', 1)[-1]).lower()
    _lname = {'s3m': 'load_s3m_native',
              'xm':  'load_xm_native',
              'mod': 'load_mod_native'}.get(fmt)
    loader = getattr(me, _lname, None) if _lname else None
    _archived_xm = False
    if loader is None and _lname:
        # mikit_engine has no native loader for this format (notably XM) — fall
        # back to the archived player. Its ITPlayer.run() yields the SAME
        # VoiceSegment shape (channel/sample_idx/loop/tick_states) via the
        # validated render_pcm XM engine, and now records _tick_tempos too, so the
        # integer-timing wall-clock remap works for long XM songs.
        import mod_player_archived as _mpa
        loader = getattr(_mpa, _lname, None)
        _archived_xm = (fmt == 'xm')
    if loader is None:
        return None, {'error': f'no native loader for {fmt}'}, 0.0
    player = loader(modfile)
    _cp = list(getattr(player, 'channel_pan', []) or [])
    if not chan_pan and _cp and all(int(p) == 32 for p in _cp):
        # ROOT CAUSE on e.g. ascent.s3m: the S3M master-volume bit7 is CLEAR = ST3's
        # MONO flag, which mikit honours by forcing every voice to centre (authentic).
        # VLC/libmodplug IGNORES the mono flag and plays the stereo field anyway —
        # and that is the rendering the user prefers. Override at the bake layer
        # (the engine itself stays oracle-faithful).
        if getattr(player, 's3m_mono', False):
            player.s3m_mono = False
        # Degenerate ALL-CENTER module (no usable pan table -> mikit defaults everything
        # to 32 -> literally mono output). VLC/libmodplug applies the classic ST3
        # alternating L/R soft defaults in this case (measured: their ascent.s3m render
        # has side/mid 0.34 while ours was 0.003). Match that: 13/51 alternating.
        for _i in range(len(player.channel_pan)):
            _pv = 13 if (_i % 2 == 0) else 51
            player.channel_pan[_i] = _pv
            # columns snapshot channel_pan at init — write through or the sim ignores us
            if hasattr(player, 'columns') and _i < len(player.columns):
                player.columns[_i].cp = _pv
                player.columns[_i].np = _pv
        print(f"   🎛  pan: module is all-center/mono -> ST3 alternating L/R defaults (13/51) applied, VLC-style")
    if chan_pan:
        # --pan CH PAN: override channel DEFAULT pan (0..64) before the sim runs;
        # authored 8xx/S8x pan effects still apply on top, like a tracker default.
        for _ci, _pv in chan_pan.items():
            if 0 <= _ci < len(getattr(player, 'channel_pan', []) or []):
                _pc = max(0, min(64, int(_pv)))
                player.channel_pan[_ci] = _pc
                if hasattr(player, 'columns') and _ci < len(player.columns):
                    player.columns[_ci].cp = _pc   # columns snapshot pans at init — write through
                    player.columns[_ci].np = _pc
    segments = player.run()
    if _archived_xm:
        # XM GLOBAL→COMPACT sample remap: mod_player's GLSL samples[] table is
        # COMPACT (one slot per INSTRUMENT = its first sample, slot i = inst i+1),
        # but the archived XM sim indexes samples GLOBALLY — every multi-sample
        # instrument advances the counter by its full slot count. Unremapped,
        # any instrument after a multi-sample one points past the real table
        # into zero-length filler (monkey_island_part_2.xm: inst3 owns 16 slots,
        # so inst4's voices read samples[18] ⇒ instruments 4-10 dead silent).
        # note_to_sample holds 1-BASED global indices (0 = none), so empty
        # instruments contribute nothing and there are no collisions. Mapping
        # non-first samples to the same slot matches the Phase-1 flatten (the
        # compact table only carries each instrument's first sample). Doing
        # this BEFORE helix_map/loop_declick/inst_pan keeps their compact-space
        # keys consistent for XM too.
        _g2c = {}
        for _ii, _it in enumerate(getattr(player, 'instruments', []) or []):
            for _g1 in set(getattr(_it, 'note_to_sample', []) or []):
                if _g1 > 0:
                    _g2c[_g1 - 1] = _ii
        _nrm = 0
        for seg in segments:
            _c = _g2c.get(int(seg.sample_idx))
            if _c is not None and _c != seg.sample_idx:
                seg.sample_idx = _c
                _nrm += 1
        if _nrm:
            print(f"   🔧 XM sample remap: {_nrm} voice segment(s) global→compact (multi-sample instrument offset)")
    if helix_map:
        # --helix v2: each (sample, play-channel) may have its own quadrant-
        # convolved sample VARIANT (appended by _helix_convolve_samples).
        # Remap every voice segment to the right copy BEFORE the bake scans
        # loop bounds — variants carry the base's loops, so loop_of picks
        # them up from the segments naturally.
        _hm_n = 0
        for seg in segments:
            _v = helix_map.get((int(seg.sample_idx), int(getattr(seg, 'channel', 0))))
            if _v is not None and _v != seg.sample_idx:
                seg.sample_idx = _v
                _hm_n += 1
        if _hm_n and not quiet:
            print(f"   🌀 helix: {_hm_n} voice segment(s) remapped to quadrant variants")
    if loop_declick:
        # tlLoop DECLICK: tlGetOutput wraps on the bounds packed HERE (bake/mikit),
        # NOT on the VQ SampleInfo bounds the earlier declicker fixed — so seam
        # steps (ascent smp7: +13 int8 at the wrap) clicked on every loop pass.
        # loop_declick = {sample_idx: (ls, le_nudged)} computed by mod_player from
        # the actual PCM (player-aligned nudge, <=50 samples, never detunes).
        _ld_n = 0
        for seg in segments:
            _lo = loop_declick.get(int(seg.sample_idx))
            if _lo and int(seg.loop_end) != int(_lo[1]):
                seg.loop_start, seg.loop_end = int(_lo[0]), int(_lo[1])
                _ld_n += 1
        if _ld_n:
            print(f"   \u2702\ufe0f  timeline loop-declick: nudged loop bounds on {_ld_n} segment(s) (tlLoop seam wraps)")
    if sep is not None and sep < 0.999:
        # --sep: VLC/libopenmpt-style stereo-separation narrowing — every voice's pan
        # is pulled toward center by the same factor (0.65 ≈ VLC's comfortable
        # headphone field; 1.0 = authentic tracker pan). Applied BEFORE --inst-pan
        # so explicit per-instrument overrides stay exact.
        _sp = max(0.0, float(sep))
        for seg in segments:
            if seg.tick_states:
                seg.tick_states = [t[:3] + (0.5 + (t[3] - 0.5) * _sp,) + t[4:]
                                   for t in seg.tick_states]
    if inst_pan:
        # --inst-pan INST:PAN: force the pan of every voice played with this
        # sample, wherever it plays. tick_states = (abs_tick, freq, vol, PAN, pos…)
        # with pan in 0..1 (0=L, 0.5=center, 1=R) = pan64/64.
        for seg in segments:
            _ov = inst_pan.get(seg.sample_idx)
            if _ov is None or not seg.tick_states:
                continue
            _p01 = max(0.0, min(1.0, int(_ov) / 64.0))
            seg.tick_states = [t[:3] + (_p01,) + t[4:] for t in seg.tick_states]
    # FIXED integer tick rate: 100 Hz → exactly 44100/100 = 441 samples/tick, so
    # the GLSL reader can do ALL timing in integer sample space. float32
    # playbackTime loses sub-sample precision past ~153 s and jitters the read
    # position → audible clicks late in long songs (e.g. skyscraper pattern 44+).
    # Always remap abs_tick → wall-seconds × 100 (covers constant AND variable
    # tempo); 100 Hz is finer than the native tick rate so onset rounding (±5 ms)
    # is below MikIT's own tick quantization → inaudible.
    tps = 100.0
    tempos = getattr(player, '_tick_tempos', None)
    tick_seconds = None
    if tempos:
        tick_seconds = [0.0] * (len(tempos) + 1)
        acc = 0.0
        for i, bpm in enumerate(tempos):
            tick_seconds[i] = acc
            acc += 2.5 / max(int(bpm), 1)
        tick_seconds[len(tempos)] = acc
    glsl, stats = build_timeline_glsl(player, segments, tps, n_samples=n_samples,
                                      tick_seconds=tick_seconds, quiet=quiet, **tol)
    return glsl, stats, tps


if __name__ == '__main__':
    import sys
    f = sys.argv[1] if len(sys.argv) > 1 else 'pod.s3m'
    g, st, tps = bake_from_module(f, quiet=False)
    print(f"stats: {st}")
    print(f"glsl head:\n{g[:400]}")
    open('/tmp/_seg_test.glsl', 'w').write(g)
    print(f"wrote /tmp/_seg_test.glsl ({len(g)} bytes)")
