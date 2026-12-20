#!/usr/bin/env python3
"""
bake_nna.py — Bake the MIKIT_TICKLOG per-tick per-voice stream into a compact
binary blob for the stateless 50-voice GLSL replay (task #16), and validate the
blob by replaying it in pure Python (the exact logic the GLSL will run) against
both nna_replay.render and the mikIT oracle.

Blob format (little-endian), the GLSL reads it via getU32/getByte over bytes:

  HEADER (32 B):
    u32 magic = 0x314E4E41 ('NNA1')
    u32 sr            (44100)
    u32 tick_samp     (derived from song bpm, e.g. 735 @ bpm150, 848 @ bpm130)
    u32 n_ticks
    u32 n_samples     (entries in SAMPLE TABLE; handle indexes this directly)
    u32 n_records
    u32 pcm_bytes
    u32 pcm_base      (byte offset of PCM region from blob start)

  SAMPLE TABLE: n_samples × 16 B:
    u32 pcm_off       (byte offset into PCM region; int8 => == sample index)
    u32 length
    u32 rep_pt
    u32 rep_len_flags (rep_len in low 24 bits, bit24 = ping-pong/bidi;
                       bit24 not bit31 so getU32 stays a positive GLSL int;
                       bits 25-27 = sh: a no-loop sample of 524,288+ frames
                       stores `current` in 1/2^(12-sh) frame units, see bake)

  TICK INDEX: (n_ticks+1) × u32  cumulative record-start offsets
              tick T's records are [idx[T], idx[T+1])

  RECORDS: n_records × 12 B  (grouped by tick, sorted by ch within a tick):
    u32 current                  (CONTINUOUS folded phase @ tick start, 4096 fp)
    u32 (handle<<24) | freq       (freq 24-bit, handle 8-bit)
    u32 (fade<<16) | (vol<<8) | pan   (fade bit16 = onset 32-smp fade-in; bit 31 = this tick's
                                       step is one up, STEP_DITHER: keeps the exact rate)

  TICK STARTS (only when the song changes tempo, Txx): (n_ticks+1) x u32, the
              sample where each tick starts (each tick timed by its own tempo);
              present iff pcm_base - (records end) == (n_ticks+1)*4.

  PCM REGION: pcm_bytes of signed int8, all samples concatenated.

Replay per output sample `samp`:
    T = samp // 848 ; rel = samp - T*848
    for r in idx[T] .. idx[T+1]:
        cur, hf, vp = record[r]
        handle=hf>>24; freq=hf & 0xFFFFFF; vol=(vp>>8)&0xFF; pan=vp & 0xFF
        step = (freq*4096)//_MIXRATE_SR + (vp >> 31)   # integer fixed-point step (+1: exact rate)
        pos  = (cur + rel*step) / 4096
        fold (forward / bidi) per sample table; 2-tap linear fetch
        g=vol/4096; pr=pan/256; pl=1-pr ;  L+=s*g*pl ; R+=s*g*pr
"""
import sys, os, csv, struct, wave
try:                                   # shared render rate (--mixrate 44|48)
    import mixrate as _mixrate
    _MIXRATE_SR = _mixrate.SR()
except Exception:
    _MIXRATE_SR = 44100
import numpy as np
import nna_replay as N

SR = N.SR; TS = N.TICK_SAMP
TICKLEN = None      # set by emit_nna_ticklog.emit for a song with Txx changes: {csv, bytes, ts, ticklen}
MAGIC = 0x314E4E41
PHASE_WRAP = 1 << 19    # frames: a 4096 fixed-point phase in a signed 32-bit int wraps here
STEP_DITHER = True      # each tick: step or step+1, whichever keeps the voice nearest its exact rate

RAMP = 32                                           # onset anti-click fade (samples)

def _fold_store(length, rep_pt, rep_len, bidi, phase_fp):
    """Reduce a monotonic 4096-fixed-point phase into a bounded value that the
    GLSL/replay fold reproduces sample-for-sample (subtracts whole fold periods,
    preserving both the integer fold and the 12-bit fraction). Keeps `current`
    within u32 for arbitrarily long-playing looped voices.

    BIDI keeps a SAWTOOTH over the double-period [base, base+2*rep_len): fetch_lin
    reflects it into a CONTINUOUS triangle sweep (the real ping-pong), which is
    click-free. Do NOT re-fold to render_pcm's "physical triangle / bounce-off-the-
    top" here: that re-anchors per tick and produces a derivative CORNER at the
    turnaround => the repeating clank/click the user heard (render_pcm itself has
    this artifact; the sawtooth build jeff_nna_shadertoy is the EAR-CORRECT one)."""
    if phase_fp < 0: phase_fp = 0
    if rep_len > 0 and bidi:
        base = rep_pt * 4096; period = 2 * rep_len * 4096
        return base + ((phase_fp - base) % period) if phase_fp >= base else phase_fp
    elif rep_len > 0:
        base = rep_pt * 4096; loop_end = (rep_pt + rep_len) * 4096; period = rep_len * 4096
        return base + ((phase_fp - base) % period) if phase_fp >= loop_end else phase_fp
    else:
        cap = length * 4096
        return phase_fp if phase_fp < cap else cap   # no loop: clamp (silent past end)


def bake(src, csvp, blob_path):
    samples = N.load_pcm(src)                       # (pcm[-1,1], rep_pt, rep_len, length, itc, itr, bidi)
    # ---- parse renderable rows (kick attack OR active) grouped by tick ----
    # A kick=1 row is the attack tick: the voice (re)starts at phase 0 and plays
    # the whole tick ramping in (mikIT logs it active=0 with a STALE `current`).
    # We keep it; everything else is a kick=0/active=1 continuation.
    ticks = {}
    maxh = 0
    with open(csvp) as f:
        for r in csv.DictReader(f):
            kick = int(r['kick']); active = int(r['active'])
            if not (kick or active): continue
            T = int(r['samppos']) // TS
            h = int(r['handle']); maxh = max(maxh, h)
            fcut = int(r.get('fcut', 127)); fres = int(r.get('fres', 0))
            ticks.setdefault(T, []).append((
                int(r['ch']), h, kick, active, int(r['freq']), int(r['vol']),
                int(r['pan']), int(r['current']), fcut, fres))
    n_ticks = (max(ticks) + 1) if ticks else 0
    n_samples = maxh + 1
    # Txx: each tick lasts its own tempo's samples (emit_nna_ticklog hands them over for THIS csv)
    ticklen = None
    if TICKLEN:
        tl = TICKLEN
        if (tl.get('csv') == os.path.abspath(csvp) and tl.get('bytes') == os.path.getsize(csvp)
                and tl.get('ts') == TS and len(tl.get('ticklen', ())) >= n_ticks):
            ticklen = [int(n) for n in tl['ticklen'][:n_ticks]]
            if all(n == TS for n in ticklen):
                ticklen = None
        else:
            print(f"  ⚠ tempo map is not this tick log's ({csvp}): every tick {TS} samples")

    # ---- loop DIRECTION must match the EAR-CORRECT render_pcm engine ----
    # render_pcm folds via the mikit_engine player flags: loop_type =
    # (2 if smp.bidi_loop else 1) if smp.has_loop else 0.  nna_replay.load_pcm
    # reads the IT ping-pong bit (0x40) straight from the file, but mikit_engine
    # derives bidi_loop from a DIFFERENT flag bit, so the two disagree for JEFF93
    # (load_pcm: only smp 8,10 bidi; mikit/render_pcm: every looping smp bidi).
    # The blob is a carbon-copy of render_pcm, so the fold direction MUST follow
    # render_pcm's source — override load_pcm's bidi with the mikit player's.
    mikit_bidi = None
    try:
        import mikit_engine as _me
        _ply = _me.load_it_native(src)
        mikit_bidi = [bool(getattr(s, 'has_loop', False) and getattr(s, 'bidi_loop', False))
                      for s in _ply.samples]
    except Exception as _e:
        print(f"  (loop-dir override unavailable, using load_pcm bidi: {_e})")

    # ---- PCM region: concat int8 of referenced samples; record byte offsets ----
    pcm_chunks = []; pos = 0
    smptab = []                                     # (pcm_off,length,rep_pt,rep_len_flags)
    foldinfo = []                                   # (length,rep_pt,rep_len,bidi) per handle
    smpsh = []                                      # per handle: `current` stored >> sh (long no-loop samples)
    n_bidi_fix = 0
    for h in range(n_samples):
        pcm, rep_pt, rep_len, length, itc, itr, bidi = samples[h]
        if mikit_bidi is not None and h < len(mikit_bidi) and rep_len > 0:
            mb = mikit_bidi[h]
            if mb != bool(bidi):
                n_bidi_fix += 1
            bidi = mb                               # follow render_pcm's fold direction
        i8 = np.clip(np.round(pcm * 128.0), -128, 127).astype(np.int8)
        pcm_chunks.append(i8.tobytes())
        # A 4096 fixed-point phase wraps the GLSL int at 524,288 frames (23.8 s of a 22 kHz voice).
        # A no-loop sample that long stores `current` >> sh (1/512 frame at sh 3) and the GLSL rebases
        # its fetch near the tick's start frame; looped phases stay folded inside the loop.
        sh = 0
        if rep_len == 0:
            while sh < 7 and length + 8 >= (PHASE_WRAP << sh):
                sh += 1
        elif rep_pt + (2 if bidi else 1) * rep_len + 4096 >= PHASE_WRAP:
            print(f"  ⚠ sample {h}: its loop reaches frame {rep_pt + (2 if bidi else 1) * rep_len}, "
                  f"past {PHASE_WRAP}: the phase wraps")
        smpsh.append(sh)
        rep_len_flags = (rep_len & 0xFFFFFF) | (0x1000000 if bidi else 0) | (sh << 25)   # bit24 = bidi, 25-27 = sh
        smptab.append((pos, length, rep_pt, rep_len_flags))
        foldinfo.append((length, rep_pt, rep_len, bidi))
        pos += len(i8)
    pcm_region = b''.join(pcm_chunks)
    pcm_bytes = len(pcm_region)

    # ---- records grouped by tick + cumulative index ----
    # CONTINUOUS PHASE: rather than re-anchor to mikIT's logged `current` each
    # tick (which doesn't seamlessly continue our fold for looping voices -> a
    # per-boundary click = the audible "knock"), keep a per-channel folded phase
    # accumulator: reset to 0 on kick (fade-in), else advance by 848*step.
    # EXACT RATE: the shader's step, (freq*4096)//SR, is truncated, so a voice chained with it alone
    # runs flat by up to 1/step and drifts off mikIT over a long note (Sweet Dreams' 85 s vocal at
    # 48 kHz: 26 ms). STEP_DITHER: each tick takes step or step+1 (vp bit 31; freq stays the voice's
    # own, for surround51's lanes), whichever keeps the voice nearest its exact phase: off by at most
    # half a step per tick, never drifting. err = phase - exact, in 1/(4096*SR) frames.
    idx = [0]*(n_ticks+1)
    rec_words = []                                  # flat list of (cur, hf, vp)
    track = {}                                      # ch -> [handle, phase_fp, err]
    n_kick = 0
    n_up = 0
    err_max = 0
    for T in range(n_ticks):
        recs = sorted(ticks.get(T, []), key=lambda x: x[0])   # by ch
        seen = set()
        for rec in recs:
            ch, h, kick, active, f, v, p, cur = rec[:8]
            fcut = rec[8] if len(rec) > 8 else 127
            fres = rec[9] if len(rec) > 9 else 0
            seen.add(ch)
            length, rep_pt, rep_len, bidi = foldinfo[h]
            step_fp = (f * 4096) // SR
            fade = 0
            if kick == 1:
                # Oxx sample offset: emit_nna_ticklog puts the trigger offset in
                # the kick row's `current` (4096 fp; 0 when none). Guard with
                # mikIT's past-end rule (offset>=length → 0, mmod_it0.cpp:1157)
                # so stale/legacy logs can't start a no-loop voice in its
                # clamped-silent tail.
                phase = cur if 0 <= cur < length * 4096 else 0
                fade = 1; n_kick += 1
                err = 0
            elif ch in track and track[ch][0] == h:
                phase = track[ch][1]                # continuous (already folded)
                err = track[ch][2]
            else:
                phase = cur                         # first-seen / handle change: seed from log
                err = 0
            store_cur = _fold_store(length, rep_pt, rep_len, bidi, phase) >> smpsh[h]
            assert store_cur < 0x80000000, (h, store_cur)
            tick_n = ticklen[T] if ticklen else TS
            up = 0
            rem = f * 4096 - step_fp * SR           # exact step = step_fp + rem/SR
            if STEP_DITHER and rem:
                e_lo = err - tick_n * rem
                e_hi = e_lo + tick_n * SR
                if abs(e_hi) < abs(e_lo):
                    up = 1
                    err = e_hi
                    n_up += 1
                else:
                    err = e_lo
                err_max = max(err_max, abs(err))
            track[ch] = [h, _fold_store(length, rep_pt, rep_len, bidi, phase + tick_n * (step_fp + up)), err]
            hf = ((h & 0xFF) << 24) | (f & 0xFFFFFF)
            # vp: bits 0-7=pan, 8-15=vol, 16=fade, 17-23=cutoff(0-127), 24-30=reson(0-127), 31=step+1
            vp = ((up << 31) | ((fres & 0x7F) << 24) | ((fcut & 0x7F) << 17) |
                  ((fade & 1) << 16) | ((v & 0xFF) << 8) | (p & 0xFF))
            rec_words.append((store_cur & 0xFFFFFFFF, hf, vp))
        for ch in [c for c in track if c not in seen]:
            del track[ch]                           # voice gone: drop tracking
        idx[T+1] = len(rec_words)
    n_records = len(rec_words)
    if n_up:
        print(f"  exact-rate steps: {n_up} of {n_records} records one step up; every voice within "
              f"{err_max / (4096 * SR):.3f} frames of its exact phase")

    # ---- assemble blob ----
    hdr_sz = 32
    smptab_sz = n_samples * 16
    idx_sz = (n_ticks + 1) * 4
    rec_sz = n_records * 12
    tst_sz = (n_ticks + 1) * 4 if ticklen else 0
    pcm_base = hdr_sz + smptab_sz + idx_sz + rec_sz + tst_sz

    out = bytearray()
    out += struct.pack('<8I', MAGIC, SR, TS, n_ticks, n_samples, n_records, pcm_bytes, pcm_base)
    for (po, ln, rp, rlf) in smptab:
        out += struct.pack('<4I', po, ln, rp, rlf)
    out += struct.pack('<%dI' % (n_ticks+1), *idx)
    for (cur, hf, vp) in rec_words:
        out += struct.pack('<3I', cur, hf, vp)
    if ticklen:
        starts = [0]
        for n in ticklen:
            starts.append(starts[-1] + n)
        out += struct.pack('<%dI' % (n_ticks + 1), *starts)
        print(f"  tick starts: {n_ticks} ticks by their own tempo, {starts[-1] / SR:.3f} s "
              f"(one fixed tick: {n_ticks * TS / SR:.3f} s)")
    if any(smpsh):
        print(f"  long samples (phase past {PHASE_WRAP} frames): "
              + ', '.join(f'{h} ({foldinfo[h][0]} frames, sh {s})' for h, s in enumerate(smpsh) if s))
    assert len(out) == pcm_base, (len(out), pcm_base)
    out += pcm_region

    with open(blob_path, 'wb') as f:
        f.write(out)
    print(f"baked {blob_path}: {len(out)/1e6:.3f} MB  "
          f"(hdr+tab+idx+rec={pcm_base/1e6:.3f} MB, pcm={pcm_bytes/1e6:.3f} MB)")
    print(f"  n_ticks={n_ticks} n_samples={n_samples} n_records={n_records} n_kick(fade-in)={n_kick}"
          f" bidi-dir-overrides={n_bidi_fix}")
    return blob_path


def pack_png(blob_path, png_path):
    """Pack the blob into a 1024-wide RGBA PNG at byte offset 4 (the shader's
    getByte(b) reads pngBuffer[b+4]; getU32 is little-endian, matching the blob).
    Pixel 0 (bytes 0..3) is the reserved header the accessors skip.
    Height grows in power-of-two steps (1024/2048/4096 → 4/8/16 MB) for big
    blobs (e.g. xtense.it: 7.9 MB of NNA records). Every reader is
    height-agnostic by construction — GLSL ivec2(pi&1023, pi>>10), sound_exec
    SSBO y*1024+x, and the Buffer A proxy only mirrors the low-offset region."""
    from PIL import Image
    blob = open(blob_path, 'rb').read()
    W, ROWB = 1024, 1024 * 4
    need = 4 + len(blob)
    H = 1024
    while H * ROWB < need and H < 4096:
        H *= 2
    CAP = H * ROWB
    if need > CAP:
        raise SystemExit(f"blob {len(blob)} + 4 exceeds PNG capacity {CAP} (max 1024x4096 RGBA = 16 MB)")
    buf = bytearray(CAP)
    buf[4:4 + len(blob)] = blob
    img = Image.frombytes('RGBA', (W, H), bytes(buf))
    img.save(png_path)
    # verify lossless round-trip (PIL RGBA PNG is lossless, but prove it)
    rt = Image.open(png_path).convert('RGBA').tobytes()
    ok = rt[4:4 + len(blob)] == blob
    print(f"packed {png_path}: {W}x{H} ({CAP/1e6:.1f} MB) PNG, blob@4..{4+len(blob)}  "
          f"round-trip={'LOSSLESS' if ok else 'CORRUPT!'}")
    return png_path


def write_glsl(blob_path, common_path, sound_path, vlc_mix=False, vlc_nr=False):
    """Emit the ShaderToy Common + Sound tabs that replay the blob from the PNG
    (iChannel3) — the GLSL carbon-copy of replay_blob().  Offsets come straight
    from the blob header so the shader and blob can never disagree.

    vlc_mix — mod_player --vlc-mix: swap nnaFetch's 2-tap linear kernel for
      libmodplug's CzWINDOWEDFIR (fastmix.cpp; what VLC uses via
      MODPLUG_RESAMPLE_FIR): 8 taps, 2049-phase quantization, cutoff 0.90,
      Blackman-exact window, unity-gain + 15-bit coef rounding — computed
      analytically (no LUT). Anchor fold (bidi/forward/no-loop) identical to
      the linear path; each tap wraps/clamps by the same rules. Old body kept
      under #else (#define VLC_MIX 1 emitted). OFF → byte-identical output.
    vlc_nr — mod_player --vlc-nr: libmodplug SNDMIX_NOISEREDUCTION
      (snd_dsp.cpp:317-333) y[n] = x[n]/2 + x[n-1]/2 per channel on the master
      output (the NNA replay has no master limiter — NR is the final stage)."""
    b = open(blob_path, 'rb').read()
    magic, sr, ts, n_ticks, n_samples, n_records, pcm_bytes, pcm_base = struct.unpack('<8I', b[:32])
    assert magic == MAGIC
    smptab_base = 32
    idx_base = 32 + n_samples * 16
    rec_base = idx_base + (n_ticks + 1) * 4
    tst_base = rec_base + n_records * 12                 # tick starts (Txx songs) sit between records and PCM
    has_tst = pcm_base - tst_base == (n_ticks + 1) * 4
    assert has_tst or tst_base == pcm_base, (rec_base, n_records, pcm_base)
    long_smp = any((struct.unpack_from('<I', b, smptab_base + h * 16 + 12)[0] >> 25) & 7
                   for h in range(n_samples))
    if has_tst:                                          # the length marker: N_TICKS * TICK_SAMP >= the song
        ts = -(-struct.unpack_from('<I', b, tst_base + n_ticks * 4)[0] // max(n_ticks, 1))

    common = f"""// ============================================================================
// NNA {n_samples}-sample / 50-voice stateless PNG replay — COMMON tab
// (generated by bake_nna.py — do not hand-edit; regenerate from the blob)
//
// Blob (magic 'NNA1') is packed into the iChannel3 PNG at byte offset 4 (pixel 0
// reserved).  getByte(k) == blob[k]; getU32 is little-endian (matches struct '<').
// Replays the MIKIT_TICKLOG per-tick per-voice stream EXACTLY:
//   step  = floor(freq*4096/SR) + vp bit 31     (4096 frac; the bake's +1 keeps the exact rate)
//   posfp = current + rel*step                  (current = CONTINUOUS folded phase)
//   integer fwd / ping-pong loop fold + 2-tap linear interp
//   onset fade-in (fade bit) ramps 0->1 over NNA_RAMP samples (anti-click)
//   L += s*env*(vol/4096)*(1-pan/256) ;  R += s*env*(vol/4096)*(pan/256)
// ============================================================================

#define NNA_MAGIC      0x314E4E41
#define NNA_SR         {sr}
#define NNA_TICK_SAMP  {ts}
#define NNA_N_TICKS    {n_ticks}
#define NNA_N_SAMPLES  {n_samples}
#define NNA_RAMP       {RAMP}
#define NNA_SMPTAB     {smptab_base}
#define NNA_IDX        {idx_base}
#define NNA_REC        {rec_base}
#define NNA_PCM        {pcm_base}

// harness compat: sound_exec.py requires this exact field signature to exist
// (its glslang .length->.sampLen rename probe); unused here.
struct SampleInfo {{ int start, smpLen, loopStart; }};

// PNG byte accessors (blob @ +4).  fetchPixel is a stub macro here; the Sound
// tab #undefs it and provides the real iChannel3 function, so getByte/getU32
// cascade-resolve fetchPixel at the Sound-tab call site (matches existing build).
#define fetchPixel(pi) 0
#define getByte(byteIndex) (((fetchPixel(((byteIndex)+4)>>2) >> (24-((((byteIndex)+4)&3)<<3))) & 0xFF))
#define getU32(b) ((getByte(b)) | (getByte((b)+1)<<8) | (getByte((b)+2)<<16) | (getByte((b)+3)<<24))
"""

    sound = r"""#undef fetchPixel
#ifndef MUL1
#define MUL1 255.0
#endif
// Real fetchPixel: single-pixel int cache via iChannel3 (big-endian RGBA word).
// (sound_exec.py rewrites this body to read the PNG SSBO for CPU execution.)
int _fp_grp=-1; int _fp_c;
int fetchPixel(int pi){
    if(pi!=_fp_grp){
        _fp_grp=pi;
        vec4 _p0=texelFetch(iChannel3,ivec2(pi&1023,pi>>10),0);
        _fp_c=(int(_p0.r*MUL1+.5)<<24)|(int(_p0.g*MUL1+.5)<<16)|(int(_p0.b*MUL1+.5)<<8)|int(_p0.a*MUL1+.5);
    }
    return _fp_c;
}

// signed int8 PCM byte (blob PCM region) -> float [-1,1)
float nnaPcm(int addr){
    int bv = getByte(NNA_PCM + addr);
    if (bv >= 128) bv -= 256;
    return float(bv) * (1.0/128.0);
}

// 2-tap linear fetch with integer forward / ping-pong loop fold.
// posfp is the 4096 fixed-point monotonic sample position. Mirrors
// nna_replay.fetch_lin exactly (see derivation in bake_nna.py).
float nnaFetch(int po, int length, int rep_pt, int rep_len, bool bidi, int posfp){
    int isamp  = posfp >> 12;
    int frac12 = posfp & 4095;
    float fr   = float(frac12) * (1.0/4096.0);
    int i, i1;
    if (rep_len > 0 && bidi){
        if (isamp >= rep_pt){
            int period = 2*rep_len;
            int xi = (isamp - rep_pt) % period;            // [0, period)
            if (xi < rep_len){                              // ascending
                i = rep_pt + xi; i1 = i + 1;
            } else {                                        // descending (reflect)
                int base = rep_pt + period - xi;            // (rep_pt, rep_pt+rep_len]
                if (frac12 == 0){ i = base;     i1 = i + 1; }
                else            { i = base - 1; i1 = i + 1; fr = 1.0 - fr; }
            }
        } else { i = isamp; i1 = isamp + 1; }               // not yet looped
        i  = clamp(i,  0, length-1);
        i1 = clamp(i1, 0, length-1);
    } else if (rep_len > 0){                                // forward loop
        int loop_end = rep_pt + rep_len;
        int is = isamp;
        if (is >= loop_end) is = rep_pt + ((is - rep_pt) % rep_len);
        i  = clamp(is, 0, length-1);
        int i1r = (i + 1 >= loop_end) ? rep_pt : (i + 1);   // 2nd tap wraps to rep_pt
        i1 = clamp(i1r, 0, length-1);
    } else {                                                // no loop: clamp/hold
        if (isamp >= length-1){ i = length-1; i1 = length-1; fr = 0.0; }
        else { i = isamp; i1 = isamp + 1; }
        i  = clamp(i,  0, length-1);
        i1 = clamp(i1, 0, length-1);
    }
    return nnaPcm(po + i) * (1.0 - fr) + nnaPcm(po + i1) * fr;
}

vec2 mainSound(int samp, float time){
    if (samp < 0) return vec2(0.0);
    if (getU32(0) != NNA_MAGIC) return vec2(0.0);          // PNG not ready / bad blob
    int T = samp / NNA_TICK_SAMP;
    if (T >= NNA_N_TICKS) return vec2(0.0);
    int rel = samp - T * NNA_TICK_SAMP;
    int r0 = getU32(NNA_IDX + T*4);
    int r1 = getU32(NNA_IDX + (T+1)*4);
    float L = 0.0, R = 0.0;
    for (int r = r0; r < r1; r++){
        int rb  = NNA_REC + r*12;
        int cur = getU32(rb);
        int hf  = getU32(rb+4);
        int vp  = getU32(rb+8);
        int handle = (hf >> 24) & 0xFF;
        int freq   = hf & 0xFFFFFF;
        int vol    = (vp >> 8) & 0xFF;
        int pan    = vp & 0xFF;
        int fade   = (vp >> 16) & 1;
        int fcut   = (vp >> 17) & 0x7F;   // filter cutoff 0-127 (127=bypass)
        int fres   = (vp >> 24) & 0x7F;   // filter resonance 0-127
        int sb      = NNA_SMPTAB + handle*16;
        int po      = getU32(sb);
        int length  = getU32(sb+4);
        int rep_pt  = getU32(sb+8);
        int rlf     = getU32(sb+12);
        int rep_len = rlf & 0xFFFFFF;
        bool bidi   = (rlf & 0x1000000) != 0;
        if (length <= 0) continue;
        int step  = (freq * 4096) / NNA_SR + ((vp >> 31) & 1);   // +1: the bake's exact-rate tick
        int posfp = cur + rel * step;
        float s;
        // IT resonance filter (fcut/fres from IFC/IFR + Zxx) cannot be
        // approximated as a stateless FIR here: the it2play IIR requires
        // persistent per-voice state (old0/old1) across samples, and NNA
        // tick boundaries cause source-position discontinuities that break
        // backward-tap lookups. fcut/fres are preserved in the blob for a
        // future pre-baked filtered-audio approach. Bypass for now.
        s = nnaFetch(po, length, rep_pt, rep_len, bidi, posfp);
        float g  = float(vol) * (1.0/4096.0);
        float pr = float(pan) * (1.0/256.0);
        float env = (fade != 0) ? min(float(rel) * (1.0/float(NNA_RAMP)), 1.0) : 1.0;
        L += s * env * (g * (1.0 - pr));
        R += s * env * (g * pr);
    }
    return vec2(L, R) * 8.0;   // NNA master gain == mikIT mixer: a vol-255 hard-panned
                               // voice is ((2048*255)>>10)/1024 = 0.498 in the oracle wav
                               // (mdrv_mix.cpp maxvol path, measured LS gain 0.4971 corr
                               // 1.000 on 303 Emulator); 255/4096*8 = 0.498. The old 5.0
                               // (JEFF93 eyeball) left every NNA build 1.6x quiet vs mikIT.
}
"""

    # ── Txx tick starts / long samples: string surgery like --vlc-mix below, so a song
    # with one tempo and no 524,288+ frame sample gets the very same text as before ──
    def _nna_sub(_src, _old, _new):
        assert _src.count(_old) == 1, ('anchor', _old)
        return _src.replace(_old, _new)
    if has_tst:
        sound = _nna_sub(sound, "vec2 mainSound(int samp, float time){",
"// Txx tempo changes: tick T spans [TSTART[T], TSTART[T+1]) samples (bake_nna's tick table);\n"
"// NNA_TICK_SAMP is then only the length marker (NNA_N_TICKS*NNA_TICK_SAMP >= the song).\n"
"#define NNA_TSTART     %d\n" % tst_base
+ "vec2 mainSound(int samp, float time){")
        sound = _nna_sub(sound,
"    int T = samp / NNA_TICK_SAMP;\n"
"    if (T >= NNA_N_TICKS) return vec2(0.0);\n"
"    int rel = samp - T * NNA_TICK_SAMP;\n",
"    if (samp >= getU32(NNA_TSTART + NNA_N_TICKS*4)) return vec2(0.0);\n"
"    int T = 0, Thi = NNA_N_TICKS;                           // TSTART[T] <= samp < TSTART[Thi]\n"
"    for (int k = 0; k < (samp < -99999 ? 99999 : 32) && Thi - T > 1; k++){\n"
"        int m = (T + Thi) >> 1;\n"
"        if (getU32(NNA_TSTART + m*4) <= samp) T = m; else Thi = m;\n"
"    }\n"
"    int rel = samp - getU32(NNA_TSTART + T*4);\n")
        print(f"  Sound: tick by tick tempo table (Txx), NNA_TICK_SAMP {ts} = length marker only")
    if long_smp:
        sound = _nna_sub(sound, "        int posfp = cur + rel * step;\n",
"        // a long no-loop sample stores cur >> nsh (bake_nna sh); the fetch is rebased 4 frames\n"
"        // before the tick's start frame so the int phase never passes 524,288 frames\n"
"        int nsh   = (rlf >> 25) & 7;\n"
"        int ibase = (rep_len == 0) ? max(0, (cur >> (12 - nsh)) - 4) : 0;\n"
"        int posfp = ((cur - (ibase << (12 - nsh))) << nsh) + rel * step;\n")
        sound = _nna_sub(sound, "        s = nnaFetch(po, length, rep_pt, rep_len, bidi, posfp);\n",
                         "        s = nnaFetch(po + ibase, length - ibase, rep_pt - ibase, rep_len, bidi, posfp);\n")
        print("  Sound: long samples rebased (phase past 524,288 frames)")

    # ── --vlc-mix / --vlc-nr (VLC = libmodplug playback, 1:1; see docstring) ──
    # String surgery on the just-built template so a build WITHOUT the flags is
    # byte-identical. Old bodies stay under #else for in-file A/B (flip the 1→0).
    def _nna_brace_end(_src, _open_idx):
        _d = 0
        for _k in range(_open_idx, len(_src)):
            if _src[_k] == '{':
                _d += 1
            elif _src[_k] == '}':
                _d -= 1
                if _d == 0:
                    return _k
        return -1
    if vlc_mix:
        _fsig = ("float nnaFetch(int po, int length, int rep_pt, int rep_len,"
                 " bool bidi, int posfp){")
        _fi = sound.find(_fsig)
        _fob = sound.find('{', _fi) if _fi >= 0 else -1
        _fcb = _nna_brace_end(sound, _fob) if _fob >= 0 else -1
        if _fcb > 0:
            _old_body = sound[_fob + 1:_fcb]
            _wfir = (
"    // libmodplug CzWINDOWEDFIR 1:1 (VLC: MODPLUG_RESAMPLE_FIR; fastmix.cpp) —\n"
"    // same 8-tap windowed-sinc as mod_player --vlc-mix: 2049-phase quantization\n"
"    // (round(frac*2048)), cutoff 0.90, Blackman-exact window, per-phase unity\n"
"    // normalization, 15-bit coefficient rounding — computed analytically (no\n"
"    // LUT: ANGLE private-const budget). The anchor (i, fr) comes from the SAME\n"
"    // bidi/forward/no-loop folds as the linear path (#else below); each tap\n"
"    // then wraps/clamps by the same rules the linear second tap used.\n"
"    int isamp  = posfp >> 12;\n"
"    int frac12 = posfp & 4095;\n"
"    float fr   = float(frac12) * (1.0/4096.0);\n"
"    int i;\n"
"    bool fwd = false;\n"
"    if (rep_len > 0 && bidi){\n"
"        if (isamp >= rep_pt){\n"
"            int period = 2*rep_len;\n"
"            int xi = (isamp - rep_pt) % period;            // [0, period)\n"
"            if (xi < rep_len){ i = rep_pt + xi; }           // ascending\n"
"            else {                                          // descending (reflect)\n"
"                int base = rep_pt + period - xi;            // (rep_pt, rep_pt+rep_len]\n"
"                if (frac12 == 0){ i = base; }\n"
"                else            { i = base - 1; fr = 1.0 - fr; }\n"
"            }\n"
"        } else { i = isamp; }                               // not yet looped\n"
"        i = clamp(i, 0, length-1);\n"
"    } else if (rep_len > 0){                                // forward loop\n"
"        int loop_end = rep_pt + rep_len;\n"
"        int is = isamp;\n"
"        if (is >= loop_end) is = rep_pt + ((is - rep_pt) % rep_len);\n"
"        i = clamp(is, 0, length-1);\n"
"        fwd = true;\n"
"    } else {                                                // no loop: clamp/hold\n"
"        if (isamp >= length-1){ i = length-1; fr = 0.0; }\n"
"        else i = isamp;\n"
"        i = clamp(i, 0, length-1);\n"
"    }\n"
"    float _wfC[8];\n"
"    float _wfSum = 0.0;\n"
"    float _wfOfs = (floor(fr * 2048.0 + 0.5) - 1024.0) * (1.0 / 2048.0);\n"
"    // de-unroll poison: length is never negative, so the bound is 8 — but the\n"
"    // compiler can't prove it, so the loop stays rolled (ANGLE budget).\n"
"    for (int _wk = 0; _wk < (length < -99999 ? 99999 : 8); _wk++){\n"
"        float _wfPU  = float(_wk) - _wfOfs;           // _LPosU = c - ofs\n"
"        float _wfPos = _wfPU - 3.5;                   // _LPos  = posU - (width-1)/2\n"
"        float _wfW;\n"
"        if (abs(_wfPos) < 1e-8) _wfW = 0.90;          // center tap: wc=1, si=cutoff\n"
"        else {\n"
"            float _wfPP = _wfPos * 3.14159265358979;  // _LPos *= pi\n"
"            _wfW = (0.42 - 0.50 * cos(0.8975979010256552 * _wfPU)\n"
"                         + 0.08 * cos(1.7951958020513104 * _wfPU))\n"
"                 * sin(0.90 * _wfPP) / _wfPP;\n"
"        }\n"
"        _wfC[_wk] = _wfW;\n"
"        _wfSum += _wfW;\n"
"    }\n"
"    _wfSum = 32768.0 / _wfSum;                        // unity gain x WFIR_QUANTSCALE\n"
"    float _wfAcc = 0.0;\n"
"    int _wfLE = rep_pt + rep_len;\n"
"    for (int _wk = 0; _wk < (length < -99999 ? 99999 : 8); _wk++){\n"
"        int _wj = i + _wk - 3;                        // lut[firidx+k] * p[poshi+k-3]\n"
"        if (fwd && _wj >= _wfLE) _wj = rep_pt + (_wj - _wfLE) % rep_len;\n"
"        _wj = clamp(_wj, 0, length-1);\n"
"        // 15-bit LUT quantize incl. libmodplug's +-QUANTSCALE clamp\n"
"        _wfAcc += clamp(floor(0.5 + _wfC[_wk] * _wfSum), -32768.0, 32768.0)\n"
"                  * nnaPcm(po + _wj);\n"
"    }\n"
"    return _wfAcc * (1.0 / 32768.0);\n")
            sound = (sound[:_fi]
                     + "// ── --vlc-mix: VLC/libmodplug windowed-FIR resampler "
                       "(flip to 0 to A/B the linear kernel) ──\n"
                       "#define VLC_MIX 1\n"
                     + _fsig + "\n#if VLC_MIX\n" + _wfir
                     + "#else" + _old_body + "#endif\n}"
                     + sound[_fcb + 1:])
            print("  --vlc-mix: nnaFetch kernel → libmodplug CzWINDOWEDFIR "
                  "(8-tap WFIR, 2049 phases, cutoff 0.90, Blackman-exact; analytic)")
        else:
            print("  ⚠ --vlc-mix: nnaFetch anchor not found — kernel UNCHANGED")
    if vlc_nr:
        _msig = "vec2 mainSound(int samp, float time){"
        _mi = sound.find(_msig)
        _mob = sound.find('{', _mi) if _mi >= 0 else -1
        _mcb = _nna_brace_end(sound, _mob) if _mob >= 0 else -1
        if _mcb > 0:
            sound = (sound[:_mi]
                     + "// ── --vlc-nr: libmodplug noise reduction (snd_dsp.cpp:317-333), 1:1:\n"
                       "// y[n] = x[n]/2 + n1, n1 = x[n-1]/2 per channel on the master output\n"
                       "// (the NNA replay has no master limiter — NR is the final stage, as in\n"
                       "// libmodplug where it runs last in the DSP chain). State starts 0\n"
                       "// (nLeftNR/nRightNR reset) -> y[0] = x[0]/2. Stateless Sound pass ->\n"
                       "// the mix is evaluated at n and n-1 (2x cost). Flip to 0 to A/B off.\n"
                       "#define VLC_NR 1\n"
                     + "vec2 _vlcNrCore(int samp, float time){"
                     + sound[_mi + len(_msig):_mcb + 1]
                     + "\n\nvec2 mainSound(int samp, float time){\n"
                       "#if VLC_NR\n"
                       "    vec2 lr = _vlcNrCore(samp, time) * 0.5;\n"
                       "    if (samp > 0) lr += _vlcNrCore(samp - 1, time) * 0.5;\n"
                       "    return lr;\n"
                       "#else\n"
                       "    return _vlcNrCore(samp, time);\n"
                       "#endif\n"
                       "}"
                     + sound[_mcb + 1:])
            print("  --vlc-nr: libmodplug noise reduction (y[n]=x[n]/2+x[n-1]/2) "
                  "on the master output (2x mix evals — opt-in cost)")
        else:
            print("  ⚠ --vlc-nr: mainSound anchor not found — NR NOT applied")

    with open(common_path, 'w') as f:
        f.write(common)
    with open(sound_path, 'w') as f:
        f.write(sound)
    print(f"wrote GLSL: {common_path} ({common.count(chr(10))+1} lines), "
          f"{sound_path} ({sound.count(chr(10))+1} lines)")
    print(f"  offsets: SMPTAB={smptab_base} IDX={idx_base} REC={rec_base} PCM={pcm_base}")
    return common_path, sound_path


_NNA_DEF_NAMES = ('MAGIC', 'SR', 'TICK_SAMP', 'N_TICKS', 'N_SAMPLES',
                  'RAMP', 'SMPTAB', 'IDX', 'REC', 'PCM')
_NNA_SENT0 = '// >>> NNA_DEFINES (auto-generated by bake_nna.py — do not edit) >>>'
_NNA_SENT1 = '// <<< NNA_DEFINES <<<'


def emit_json(common_path, sound_path, png_path, json_path):
    """Refresh `json_path` (the one-click ShaderToy import descriptor) so it loads
    the CURRENT NNA build, keeping the existing visualizer passes (Buffer B / Image
    / Buffer A) intact.  Run automatically at the end of every bake so the import
    JSON never drifts from the blob.

      - Common: keep the visualizer Common verbatim (its periodToFreq / popcount16 /
        _synthWave / fetchTick are needed by Image+Buffer A, and its getByte/getU32/
        fetchPixel macros are byte-identical to the NNA build's), with the 10 NNA_*
        blob-offset defines REFRESHED (stripped + re-appended between sentinels, so
        re-bakes with a different blob layout stay in sync).
      - Sound : the NNA replay code; iChannel3 = base64-embedded PNG (self-contained
        audio, decoded once).
      - Buffer A iChannel3 = LOCAL PNG path (a ~2 MB base64 in a per-frame buffer
        pass is what froze ShaderToy after one frame; the file already holds the
        NNA blob).  Image / Buffer B untouched.

    Idempotent: safe on a pristine OR an already-emitted JSON.  Requires json_path
    to exist (it carries the visualizer passes); otherwise emit is skipped with a note.

    NOTE: Buffer A still decodes the PNG with the TIMELINE layout, so its spectrum
    visuals are wrong on the NNA blob (audio is unaffected; reconcile under task #13)."""
    import json as _json, base64 as _b64, os as _os, re as _re, shutil as _shutil
    if not _os.path.exists(json_path):
        print(f"  ⚠️  {json_path} not found — JSON emit skipped (no visualizer template).")
        print(f"      Paste {_os.path.basename(common_path)} / {_os.path.basename(sound_path)}")
        print(f"      + {_os.path.basename(png_path)} into ShaderToy manually, or drop a")
        print(f"      *_shadertoy.json template here and re-run.")
        return None

    d = _json.load(open(json_path))
    nna_common = open(common_path).read()
    nna_sound  = open(sound_path).read()
    png_bytes  = open(png_path, 'rb').read()
    png_datauri = 'data:image/png;base64,' + _b64.b64encode(png_bytes).decode('ascii')
    png_abs = _os.path.abspath(png_path)
    # Relative basename for Buffer A/Image ch3 (the "no base64 duplication" path).
    # An ABSOLUTE /Users/... path only resolves via file:// on the same machine
    # (root=/) — it 404s over http:// and off-machine, so the self-contained
    # player (served or moved) reads zeros and the viz renders black.  The bare
    # filename resolves next to the .html over BOTH file:// and http://, since the
    # PNG is always emitted alongside it.
    png_rel = _os.path.basename(png_abs)
    # Unique texture ID per PNG content — prevents ShaderToy from serving a
    # stale cached texture from a previous import (it caches by id).
    import hashlib as _hl
    _png_id = 'dat' + _hl.md5(png_bytes).hexdigest()[:5]

    _re_def = _re.compile(r'#define\s+NNA_(%s)\b' % '|'.join(_NNA_DEF_NAMES))
    nna_defs = [ln for ln in nna_common.splitlines() if _re_def.match(ln.strip())]
    assert len(nna_defs) == len(_NNA_DEF_NAMES), (len(nna_defs), nna_defs)
    _OLD_COMMENTS = ('NNA blob offsets (appended', 'stateless NNA Sound replay',
                     'kept verbatim so Image/Buffer A')

    def _refresh_common(code):
        # NNA builds store the magic 'ANN1' (0x414E4E31) at PIXEL 1, whereas the
        # timeline template's shared _pngOk() macro checks 'MOD' at PIXEL 0.  Every
        # pass that gates on _pngOk() (Buffer A, Image) calls the MACRO, so the inline
        # _MOD_MAGIC→_NNA_MAGIC replace below never reaches them — it only matches the
        # expanded string, not `_pngOk()`.  Patch the Common definition itself so the
        # gate passes for NNA; otherwise Buffer A returns vec4(0) and the whole viz
        # blacks out (audio still plays — the Sound pass has its own getU32==NNA_MAGIC
        # check).  Idempotent: a no-op once already NNA-form.
        code = code.replace('#define _pngOk() (fetchPixel(0)==MAGIC)',
                            '#define _pngOk() (fetchPixel(1)==0x414E4E31)')
        # drop any previously-appended NNA define block (sentinel-delimited OR the
        # older free-form one) so we re-append a fresh, in-sync block — idempotent.
        out, skip = [], False
        for ln in code.splitlines():
            if _NNA_SENT0 in ln: skip = True; continue
            if _NNA_SENT1 in ln: skip = False; continue
            if skip: continue
            if _re_def.match(ln.strip()): continue
            if any(c in ln for c in _OLD_COMMENTS): continue
            out.append(ln)
        while out and out[-1].strip() == '': out.pop()
        return ('\n'.join(out) + '\n\n' + _NNA_SENT0 + '\n'
                + '\n'.join(nna_defs) + '\n' + _NNA_SENT1 + '\n')

    bak = json_path + '.timeline.bak'                      # one-time pristine backup
    if not _os.path.exists(bak):
        _shutil.copy2(json_path, bak)

    _SMP = {"filter": "nearest", "wrap": "clamp", "vflip": "false",
            "srgb": "false", "internal": "byte"}
    # ShaderToy-import fixes applied to the visualizer passes so the JSON works on
    # the public web editor (where Buffer A's local PNG path can't load):
    #   _pngOk: timeline 'MOD'@px0  ->  NNA 'ANN1'@px1   (else the Image blacks out)
    #   Image fetchPixel: Buffer A proxy -> its OWN embedded PNG on iChannel3
    # Both are string-replaces, so they're no-ops if a template already has them.
    _MOD_MAGIC   = 'fetchPixel(0)==((77<<24)|(79<<16)|(68<<8))'
    _NNA_MAGIC   = 'fetchPixel(1)==0x414E4E31'
    _PROXY_FETCH = 'texelFetch(iChannel1,ivec2(pi&1023,PNG_PROXY_ROW+(pi>>10)),0)'
    _DIRECT_FETCH = 'texelFetch(iChannel3,ivec2(pi&1023,pi>>10),0)'
    done = {'common': False, 'sound': False, 'sound_png': False,
            'bufA_png': False, 'image_png': False}
    for rp in d['renderpass']:
        ty, nm = rp.get('type'), rp.get('name')
        if ty == 'common':
            rp['code'] = _refresh_common(rp['code']); done['common'] = True
        elif ty == 'sound':
            rp['code'] = nna_sound; done['sound'] = True
            for i in rp.get('inputs', []):
                if i.get('channel') == 3 or i.get('id') in ('dataPNG3', _png_id):
                    i['id'] = _png_id; i['filepath'] = png_datauri; i['sampler'] = dict(_SMP); done['sound_png'] = True
        elif nm == 'Buffer A':
            rp['code'] = rp['code'].replace(_MOD_MAGIC, _NNA_MAGIC)
            for i in rp.get('inputs', []):
                if i.get('channel') == 3 or i.get('id') in ('dataPNG3', _png_id):
                    i['id'] = _png_id; i['filepath'] = png_rel; i['sampler'] = dict(_SMP); done['bufA_png'] = True
        elif nm == 'Image':
            # Does the Image actually read the data-PNG on iChannel3?  Only when
            # its fetchPixel is (or gets) wired to iChannel3 (_DIRECT_FETCH).
            # Feedback vizzes (Swiss/island) instead keep Buffer B on iChannel3
            # for their tunnel and read audio from Buffer A rows — clobbering ch3
            # there is both wrong (breaks the tunnel — task #13) and a crash
            # (leaves type:"buffer" pointing at the PNG id → buffers[-1] undefined).
            img_needs_png = (_PROXY_FETCH in rp['code']) or (_DIRECT_FETCH in rp['code'])
            code = rp['code'].replace(_MOD_MAGIC, _NNA_MAGIC).replace(_PROXY_FETCH, _DIRECT_FETCH)
            # ── NNA vol-bar injection ─────────────────────────────────────────
            # Add a per-channel volume bar strip (VH px) between TRACK header
            # and tracker rows.  Uses NNA blob records: for column tc, scan
            # the current tick's records and take the max vol of any voice
            # with handle%NUM_CHANNELS==tc.  Gradient: bright left→dark right.
            _vb_anchor = '    float tTop = ty+CH+3.;'
            # ── same visual as maxmlism XM bars: bevel + gradient + decay ──────
            # Data source: NNA blob tick records (handle→column, vol from vp).
            # Scan back up to 24 ticks to find last voice for each column, then
            # apply the same pow(0.75, ticksBack) decay — identical look to XM.
            _vb_new = (
                '    const float VH   = 8.;\n'
                '    float tHdrBot = ty+CH+3.;\n'
                '    float tTop = tHdrBot+VH;\n'
                '    {\n'
                '        const vec3 bTC[4] = vec3[](TC0,TC1,TC2,TC3);\n'
                '        if(fp.y >= tHdrBot && fp.y < tHdrBot+VH) {\n'
                '            float sy  = fp.y - tHdrBot;\n'
                '            float _xH = fp.x - txOff;\n'
                '            if(_xH >= 0.0) {\n'
                '                int tc = int(_xH / TW);\n'
                '                float cx = _xH - float(tc)*TW;\n'
                '                if(tc >= 0 && tc < NUM_CHANNELS && cx > 1.0 && cx < TW-1.0) {\n'
                '                    // Scan back through NNA ticks to find last voice for this\n'
                '                    // column (mapped as handle % NUM_CHANNELS == tc)\n'
                '                    int Tcur = int(iTime * float(NNA_TICK_SAMP)) / NNA_TICK_SAMP;\n'
                '                    Tcur = clamp(Tcur, 0, NNA_N_TICKS-1);\n'
                '                    float effVol = 0.0;\n'
                '                    for(int tb = 0; tb < 24; tb++) {\n'
                '                        int Tt = Tcur - tb;\n'
                '                        if(Tt < 0) break;\n'
                '                        int r0 = getU32(NNA_IDX + Tt*4);\n'
                '                        int r1 = getU32(NNA_IDX + (Tt+1)*4);\n'
                '                        float bestV = 0.0;\n'
                '                        for(int r = r0; r < r1; r++) {\n'
                '                            int rb = NNA_REC + r*12;\n'
                '                            int hf = getU32(rb+4);\n'
                '                            int vp = getU32(rb+8);\n'
                '                            int h  = (hf >> 24) & 0xFF;\n'
                '                            if((h % NUM_CHANNELS) == tc) {\n'
                '                                float v01 = float((vp>>8)&0xFF)/255.0;\n'
                '                                if(v01 > bestV) bestV = v01;\n'
                '                            }\n'
                '                        }\n'
                '                        if(bestV > 0.0) {\n'
                '                            // fractional tick within current tick for smooth decay\n'
                '                            float fracT = float(tb) + fract(iTime * float(NNA_TICK_SAMP) / float(NNA_TICK_SAMP));\n'
                '                            effVol = bestV * pow(0.75, fracT);\n'
                '                            break;\n'
                '                        }\n'
                '                    }\n'
                '                    // Same bevel + gradient as maxmlism XM bars\n'
                '                    vec3 trkCol = bTC[tc & 3];\n'
                '                    bool topE = sy < 1.0, botE = sy >= VH-1.0;\n'
                '                    bool lftE = cx < 2.0, rgtE = cx >= TW-2.0;\n'
                '                    bool fill = sy >= 2.0 && sy < 6.0;\n'
                '                    if(topE || rgtE) {\n'
                '                        col = max(col*0.20, vec3(0.05,0.02,0.02));\n'
                '                    } else if(botE || lftE) {\n'
                '                        col = min(vec3(1.0), col+vec3(0.22,0.22,0.32));\n'
                '                    } else if(fill) {\n'
                '                        float barW = effVol*(TW-4.0);\n'
                '                        if(cx-1.0 < barW) {\n'
                '                            float t = (cx-1.0)/max(barW,1.0);\n'
                '                            col = clamp(mix(trkCol*1.6,trkCol*0.5,t),vec3(0),vec3(1));\n'
                '                        } else { col *= 0.10; }\n'
                '                    } else { col *= 0.18; }\n'
                '                }\n'
                '            }\n'
                '        }\n'
                '    }\n')
            if _vb_anchor in code and _vb_anchor not in _vb_new:
                code = code.replace(_vb_anchor, _vb_new, 1)
                # Also fix tTop references in track header bevel
                code = code.replace(
                    'else if(fp.y >= ty && fp.y < tTop) {',
                    'else if(fp.y >= ty && fp.y < tHdrBot) {')
                code = code.replace(
                    'fp.y > tTop - 2.0',
                    'fp.y > tHdrBot - 2.0')
                code = code.replace(
                    '/ max(tTop - ty, 1.0)',
                    '/ max(tHdrBot - ty, 1.0)')
            rp['code'] = code
            if img_needs_png:
                ins = rp.setdefault('inputs', [])
                img3 = next((i for i in ins if i.get('channel') == 3), None)
                if img3 is None:
                    img3 = {'channel': 3}; ins.append(img3)
                # MUST set type:"texture" — an existing ch3 may be a buffer
                # (Swiss/island Buffer B); leaving type:"buffer" with the PNG id
                # crashes piLibs (buffers[assetID_to_bufferID(pngId)=-1]).
                img3['type'] = 'texture'; img3['ctype'] = 'texture'; img3['id'] = _png_id
                img3['filepath'] = png_datauri; img3['sampler'] = dict(_SMP); done['image_png'] = True

    if not (done['common'] and done['sound']):
        miss = 'Common' if not done['common'] else 'Sound'
        print(f"  ⚠️  JSON has no {miss} pass — emit skipped, {json_path} left unchanged.")
        return None
    _json.dump(d, open(json_path, 'w'))

    # ---- verify round-trip ----
    d2 = _json.load(open(json_path))
    com = next(r['code'] for r in d2['renderpass'] if r['type'] == 'common')
    snd = next(r for r in d2['renderpass'] if r['type'] == 'sound')
    # ok_vis is ADVISORY only: some legitimate template layouts keep
    # periodToFreq/popcount16 in the IMAGE tab rather than Common (e.g. the
    # const-array fallback template) — that renders fine, so warn, don't die.
    ok_vis = ('periodToFreq' in com) and ('popcount16' in com)
    ok_def = all(('#define NNA_' + k) in com for k in _NNA_DEF_NAMES)
    sp = next(i for i in snd['inputs'] if i.get('id') == _png_id)['filepath']
    ok_png = sp.startswith('data:image/png;base64,') and _b64.b64decode(sp.split(',', 1)[1]) == png_bytes
    assert ok_def and ok_png, (ok_def, ok_png)
    if not ok_vis:
        print("  ⚠️  visualizer helpers (periodToFreq/popcount16) not in Common — "
              "template keeps them in Image; fine, continuing.")
    print(f"wrote {json_path}: {_os.path.getsize(json_path)/1e6:.2f} MB  (ready to import)")
    print(f"  Common: visualizer kept (periodToFreq/popcount16) + {len(nna_defs)} NNA defines refreshed")
    print(f"  Sound : NNA replay, iChannel3=base64 PNG (round-trip verified)"
          + ("" if done['bufA_png'] else "  [no Buffer A dataPNG3]"))
    if done['image_png']:
        print(f"  Image  : iChannel3=base64 PNG (fetchPixel reads NNA blob directly)")
    else:
        print(f"  Image  : iChannel3 left intact (feedback viz keeps Buffer B on ch3)")
    print(f"  BufferA: iChannel3=local PNG path")
    return json_path


def build_nna(src, out_base, json_template=None, vol_min=1, tmp_dir='/tmp',
              vlc_mix=False, vlc_nr=False):
    """One call = a complete NNA `--png` ShaderToy build for an IT/S3M/MOD file:
       emit per-tick per-voice stream (mikIT) -> bake blob -> PNG + Common/Sound GLSL
       -> import JSON with the web-import fixes (_pngOk magic + Image-direct PNG).
    `json_template` supplies the visualizer passes (Image/Buffer A/Buffer B); defaults
    to the bundled _nna_template.json. A fresh mod_player.py {base}_shadertoy.json also
    works — emit_json patches its Image pass.
    Returns the json path. Outputs {out_base}_{player_data.png, shadertoy_*.glsl, shadertoy.json}."""
    import emit_nna_ticklog as _E, shutil as _sh, os as _os
    if json_template is None:
        json_template = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '_nna_template.json')
    csv  = _os.path.join(tmp_dir, f'{out_base}_nna_tick.csv')
    blob = _os.path.join(tmp_dir, f'{out_base}_nna.bin')
    png, com, snd, jsn = (f'{out_base}_player_data.png', f'{out_base}_shadertoy_common.glsl',
                          f'{out_base}_shadertoy_sound.glsl', f'{out_base}_shadertoy.json')
    _E.emit(src, csv, vol_min)
    bake(src, csv, blob)
    pack_png(blob, png)
    write_glsl(blob, com, snd, vlc_mix=vlc_mix, vlc_nr=vlc_nr)
    if _os.path.abspath(json_template) != _os.path.abspath(jsn):
        _sh.copy(json_template, jsn)
    emit_json(com, snd, png, jsn)
    return jsn


def load_blob(blob_path):
    b = open(blob_path, 'rb').read()
    magic, sr, ts, n_ticks, n_samples, n_records, pcm_bytes, pcm_base = struct.unpack('<8I', b[:32])
    assert magic == MAGIC, "bad magic"
    o = 32
    smptab = []
    smpsh = []
    for i in range(n_samples):
        po, ln, rp, rlf = struct.unpack('<4I', b[o:o+16]); o += 16
        smptab.append((po, ln, rp, rlf & 0xFFFFFF, bool(rlf & 0x1000000)))
        smpsh.append((rlf >> 25) & 7)
    idx = list(struct.unpack('<%dI' % (n_ticks+1), b[o:o+(n_ticks+1)*4])); o += (n_ticks+1)*4
    recs = np.frombuffer(b[o:o+n_records*12], np.uint32).reshape(-1, 3); o += n_records*12
    tstart = None
    if pcm_base - o == (n_ticks + 1) * 4:
        tstart = list(struct.unpack('<%dI' % (n_ticks + 1), b[o:pcm_base]))
    pcm = np.frombuffer(b[pcm_base:pcm_base+pcm_bytes], np.int8).astype(np.float32) / 128.0
    return dict(sr=sr, ts=ts, n_ticks=n_ticks, n_samples=n_samples, smptab=smptab,
                idx=idx, recs=recs, pcm=pcm, smpsh=smpsh, tstart=tstart)


def replay_blob(blob, n_out):
    """Pure-Python replay of the blob — exactly what the GLSL will compute."""
    B = load_blob(blob)
    smptab, idx, recs, pcm = B['smptab'], B['idx'], B['recs'], B['pcm']
    ts = B['ts']   # ALWAYS use blob-embedded ts — not the global (which may differ)
    tstart = B['tstart'] or [T * ts for T in range(B['n_ticks'] + 1)]   # Txx songs: each tick its own length
    out = np.zeros((n_out, 2), np.float32)
    rel = np.arange(max(np.diff(tstart).max(), 1) if B['n_ticks'] else ts, dtype=np.float64)
    for T in range(B['n_ticks']):
        s0 = tstart[T]; s1 = min(tstart[T+1], n_out); L = s1-s0
        if L <= 0: break
        acc = np.zeros((L, 2), np.float32)
        for r in range(idx[T], idx[T+1]):
            cur = int(recs[r, 0]); hf = int(recs[r, 1]); vp = int(recs[r, 2])
            h = hf >> 24; freq = hf & 0xFFFFFF
            vol = (vp >> 8) & 0xFF; pan = vp & 0xFF; fade = (vp >> 16) & 1
            po, length, rep_pt, rep_len, bidi = smptab[h]
            if length <= 0: continue
            step = ((freq * 4096) // SR + (vp >> 31)) / 4096.0
            pos = (cur << B['smpsh'][h])/4096.0 + rel[:L]*step
            s = N.fetch_lin(pcm[po:po+length], rep_pt, rep_len, length, pos, bidi)
            g = vol/4096.0; pr = pan/256.0; pl = 1.0 - pr
            env = np.minimum(rel[:L]/float(RAMP), 1.0).astype(np.float32) if fade else 1.0
            acc[:, 0] += s*(g*pl)*env; acc[:, 1] += s*(g*pr)*env
        out[s0:s1] += acc
    return out


if __name__ == '__main__':
    src  = sys.argv[1] if len(sys.argv) > 1 else 'JEFF93.IT'
    csvp = sys.argv[2] if len(sys.argv) > 2 else '/tmp/jeff_tick.csv'
    orcp = sys.argv[3] if len(sys.argv) > 3 else '/tmp/jeff_oracle.wav'
    blob = sys.argv[4] if len(sys.argv) > 4 else '/tmp/jeff_nna.bin'

    # Canonical jeff naming so the existing JSON tooling (jeff_shadertoy.json /
    # mod_player --emit-json) and sound_exec base `jeff_shadertoy` pick these up:
    #   tabs  -> jeff_shadertoy_{common,sound}.glsl
    #   PNG   -> jeff_player_data.png  (sound_exec derives base.replace('_shadertoy',''))
    png  = sys.argv[5] if len(sys.argv) > 5 else '/Users/demos/Documents/MOD2GLSL/jeff_player_data.png'
    jsonp = sys.argv[6] if len(sys.argv) > 6 else '/Users/demos/Documents/MOD2GLSL/jeff_shadertoy.json'
    common_glsl = '/Users/demos/Documents/MOD2GLSL/jeff_shadertoy_common.glsl'
    sound_glsl  = '/Users/demos/Documents/MOD2GLSL/jeff_shadertoy_sound.glsl'

    print("baking…"); bake(src, csvp, blob)
    print("packing png…"); pack_png(blob, png)
    print("writing glsl…"); write_glsl(blob, common_glsl, sound_glsl)
    print("emitting json…"); emit_json(common_glsl, sound_glsl, png, jsonp)
    print("loading oracle…"); oracle = N.load_oracle(orcp); n_out = len(oracle)

    print("replaying blob…"); mb = replay_blob(blob, n_out)
    # NOTE: the blob uses CONTINUOUS per-voice phase (reset to 0 on kick + fade-in),
    # which intentionally diverges from nna_replay.render's per-tick re-anchoring —
    # that re-anchoring was the audible tick-boundary "knock". Validate instead by
    # (a) the tick-boundary click-ratio vs the oracle and (b) oracle correlation.
    def corr(a, b):
        d = np.linalg.norm(a)*np.linalg.norm(b); return float(np.dot(a, b)/d) if d > 0 else 0.0

    def click_ratio(mix, a=88, b=108):
        seg = (mix[:, 0]+mix[:, 1])[SR*a:SR*b]; dd = np.abs(np.diff(seg))
        off = (SR*a + np.arange(1, len(seg))) % TS; fold = np.zeros(TS)
        for o in range(TS):
            m = off == o
            if m.any(): fold[o] = dd[m].mean()
        return fold[0] / (np.median(fold) + 1e-12)
    print(f"\n[tick-boundary click-ratio t88-108] blob={click_ratio(mb):.2f}  "
          f"oracle={click_ratio(oracle):.2f}  (>>1 == residual knock)")
    for (a, b) in ((2, 8), (28, 48), (88, 108), (118, 138)):
        sl = slice(SR*a, SR*b)
        c = corr(mb[sl].ravel(), oracle[sl].ravel())
        print(f"  [blob-vs-oracle t{a}-{b}] corr={c:+.4f}")
