#!/usr/bin/env python3
"""
Render an XM/IT/MOD file to WAV using mod_player.py voice segments + decoded sample PCM.

Click-removal matches MikIT mdrv_mix.cpp:
  1. Loop-point extension: 32 guard samples past loop_end mirror loop_start
     (prevents interpolation from reading garbage across the seam).
  2. Continuous sample-position tracking across tick boundaries — no per-tick jumps.
  3. Per-sample volume ramp at voice start/end (MikIT noclick volume-increment).

Usage: python3 render_pcm.py BUTTERFL.XM [output.wav]
"""
import sys, os, struct
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mod_player as mp
import mikit_engine as me
import mod_player_archived as mpa   # ITFile/MODFile moved here from mod_player

# SKIP_NNA=1 → render only PRIMARY voices (physical channels), skipping NNA ghost
# voices (VoiceSegment.channel == -1). Isolates the non-NNA mix (no ghost
# over-summing) to test whether the primary playback is 1:1 with MikIT.
_SKIP_NNA = os.environ.get('SKIP_NNA', '0') == '1'

# Render rate comes from the shared mixrate module (--mixrate 44|48) so the
# NNA blob header, the GLSL SAMP_PER_SEC and the tick maths cannot disagree.
try:
    import mixrate as _mixrate
    SAMPLE_RATE = _mixrate.SR()
except Exception:
    SAMPLE_RATE = 44100
GUARD_SAMPLES = 32      # MikIT appends this many extra samples past loop/end


def decode_it_pcm(filename):
    """Parse IT file, decode all samples, return list of float32 arrays.

    Uses ITFile (the HTML-player path in mod_player.py) which already handles
    compressed (IT-packed) and uncompressed 8/16-bit samples.  ITFile stores
    data as int8 after high-byte extraction; we normalise to float32 here.
    """
    itf = mpa.ITFile(filename)
    result = []
    for s in itf.samples:
        if isinstance(s, dict) and s.get('data') is not None:
            d = s['data']           # np.int8 array
            result.append(d.astype(np.float32) / 128.0)
        else:
            result.append(np.zeros(1, dtype=np.float32))
    return result


def decode_mod_pcm(filename):
    """Parse MOD file, decode all samples, return list of float32 arrays.

    load_mod_native() deliberately SKIPS raw PCM (it only feeds the mikit
    timeline sim, which needs metadata not audio), so its player.samples
    have no .data — rendering them yields total silence. MODFile.parse_mod()
    DOES read the real signed-8-bit PCM, so source it from there. Mirrors
    the decode_it_pcm()/decode_xm_pcm() pattern; index-aligned with the 31
    load_mod_native sample slots.
    """
    modf = mpa.MODFile(filename)   # MODFile lives in mod_player_archived
    result = []
    for s in modf.samples:
        d = s.get('data') if isinstance(s, dict) else None
        if d is not None and len(d) > 0:
            result.append(np.asarray(d, dtype=np.int8).astype(np.float32) / 128.0)
        else:
            result.append(np.zeros(1, dtype=np.float32))
    return result


def decode_s3m_pcm(filename):
    """Parse S3M file, decode all sample PCM, return list of float32 arrays.

    load_s3m_native() feeds only the mikit timeline sim (no raw PCM), so render
    the audio from S3MFile.instruments[i]['data'] (int8, already unsigned->signed
    corrected per the file's FFI byte). Index-aligned with load_s3m_native's
    sample slots (both in file order; verified 42 == 42 on booghetti.s3m).
    """
    s3m = mp.S3MFile(filename)   # S3MFile lives in mod_player
    result = []
    for inst in s3m.instruments:
        d = inst.get('data') if isinstance(inst, dict) else None
        if d is not None and len(d) > 0:
            result.append(np.asarray(d, dtype=np.int8).astype(np.float32) / 128.0)
        else:
            result.append(np.zeros(1, dtype=np.float32))
    return result


def decode_xm_pcm(filename):
    """Parse XM file, delta-decode all samples, return list of float32 arrays."""
    with open(filename, 'rb') as f:
        blob = f.read()

    hdr_size     = struct.unpack_from('<I', blob, 60)[0]
    num_patterns = struct.unpack_from('<H', blob, 70)[0]
    num_insts    = struct.unpack_from('<H', blob, 72)[0]

    cur = 60 + hdr_size
    for _ in range(num_patterns):
        ph   = struct.unpack_from('<I', blob, cur)[0]
        ps   = struct.unpack_from('<H', blob, cur+7)[0]
        cur  = cur + ph + ps

    pcm_list = []
    for _ in range(num_insts):
        isz  = struct.unpack_from('<I', blob, cur)[0] or 29
        nsmp = struct.unpack_from('<H', blob, cur+27)[0] if cur+29 <= len(blob) else 0
        if nsmp == 0:
            cur += isz
            continue
        shsz = struct.unpack_from('<I', blob, cur+29)[0]
        sh   = cur + isz

        metas = []
        for s in range(nsmp):
            o = sh + s * shsz
            metas.append({'length': struct.unpack_from('<I', blob, o)[0],
                          'stype':  blob[o+14]})

        data_cur = sh + nsmp * shsz
        for sm in metas:
            slen, stype = sm['length'], sm['stype']
            is16 = bool(stype & 0x10)
            raw  = blob[data_cur:data_cur + slen]
            data_cur += slen

            if slen == 0 or len(raw) < slen:
                pcm_list.append(np.zeros(1, dtype=np.float32))
                continue

            if is16:
                n = slen // 2
                words = np.frombuffer(raw[:n*2], dtype=np.int16).astype(np.int32)
                acc   = (np.cumsum(words) & 0xFFFF).astype(np.uint16).view(np.int16)
                pcm_list.append(acc.astype(np.float32) / 32768.0)
            else:
                n  = slen
                b_ = np.frombuffer(raw[:n], dtype=np.uint8).astype(np.int32)
                acc = (np.cumsum(b_) & 0xFF).astype(np.uint8).view(np.int8)
                pcm_list.append(acc.astype(np.float32) / 128.0)
        cur = data_cur

    return pcm_list


def prepare_sample(smpf, loop_start, loop_end, loop_type, smp_len):
    """
    Extend sample with GUARD_SAMPLES guard values past loop_end / sample end,
    mirroring MikIT's unclick technique (mdrv_mix.cpp lines 197-230).
    Returns (extended_array, playable_length).
    """
    # Clamp loop points to actual data bounds (IT headers can have stale values
    # when sample data is empty/absent)
    loop_end   = min(loop_end,   len(smpf))
    loop_start = min(loop_start, loop_end)

    arr = np.empty(len(smpf) + GUARD_SAMPLES, dtype=np.float32)
    arr[:len(smpf)] = smpf

    if loop_type > 0 and loop_end > loop_start:
        span = loop_end - loop_start
        if loop_type == 2:  # bidi: mirror past end
            for t in range(GUARD_SAMPLES):
                arr[loop_end + t] = arr[loop_end - 1 - t] if loop_end - 1 - t >= 0 else 0.0
        else:               # forward: copy from loop_start
            for t in range(GUARD_SAMPLES):
                arr[loop_end + t] = arr[loop_start + (t % span)]
    else:
        arr[smp_len:smp_len + GUARD_SAMPLES] = 0.0  # fade to zero

    return arr


def render_all(filename, out_wav):
    fmt = mp.detect_module_format(filename).lower()
    if fmt == 'xm':
        player = mpa.load_xm_native(filename)   # XM loader lives in mod_player_archived
    elif fmt == 'it':
        player = me.load_it_native(filename)   # ITPlayer lives in mikit_engine (mp lost it)
    elif fmt == 'mod':
        player = me.load_mod_native(filename)
    elif fmt == 's3m':
        player = me.load_s3m_native(filename)   # FIXED: was load_mod_native (ProTracker) -> empty orders -> crash
    else:
        raise ValueError(f"Unsupported: {fmt}")

    segs = player.run()

    if fmt == 'xm':
        raw_pcm = decode_xm_pcm(filename)
    elif fmt == 'it':
        raw_pcm = decode_it_pcm(filename)
    elif fmt == 'mod':
        # load_mod_native skips PCM → silence. Source real PCM from MODFile
        # (same documented fix that decode_it_pcm applies for IT; the MOD
        # path never got it — caused Peak=0.0000 silent renders).
        raw_pcm = decode_mod_pcm(filename)
    elif fmt == 's3m':
        raw_pcm = decode_s3m_pcm(filename)   # FIXED: S3M was falling into the empty legacy path below
    else:
        # anything else: legacy path (reads player.samples PCM if present).
        raw_pcm = []
        for s in player.samples:
            d = s.data
            if d is None or len(d) == 0:
                raw_pcm.append(np.zeros(1, dtype=np.float32))
            elif d.dtype == np.int16:
                raw_pcm.append(d.astype(np.float32) / 32768.0)
            elif d.dtype == np.int8:
                raw_pcm.append(d.astype(np.float32) / 128.0)
            else:
                raw_pcm.append(d.astype(np.float32))

    print(f"Segments: {len(segs)}, samples: {len(player.samples)}")

    # Build extended sample buffers (loop unclick)
    smp_ext = []
    for si, s in enumerate(player.samples):
        if si < len(raw_pcm) and len(raw_pcm[si]) > 0:
            slen_i = len(raw_pcm[si])
            le = min(s.loop_end if s.loop_end > s.loop_start else slen_i, slen_i)
            ls = min(s.loop_start, le)
            lt = (2 if s.bidi_loop else 1) if s.has_loop else 0
            ext = prepare_sample(raw_pcm[si], ls, le, lt, len(raw_pcm[si]))
        else:
            ext = np.zeros(GUARD_SAMPLES + 1, dtype=np.float32)
        smp_ext.append(ext)

    # Song duration
    max_tick = max(
        (seg.end_tick if seg.end_tick >= 0 else seg.tick_states[-1][0])
        for seg in segs if seg.tick_states
    )
    tps = player.initial_tempo * 2.0 / 5.0   # ticks per second
    total_samples = int(max_tick / tps * SAMPLE_RATE) + SAMPLE_RATE * 2
    print(f"Duration: {max_tick/tps:.1f}s, tps: {tps}")

    buf_L = np.zeros(total_samples, dtype=np.float64)
    buf_R = np.zeros(total_samples, dtype=np.float64)

    FADE_SAMPLES = 32   # voice start/end micro-fade length (MikIT noclick ramp)

    n_rendered = 0
    for seg in segs:
        if not seg.tick_states:
            continue
        if _SKIP_NNA and seg.channel < 0:
            continue   # skip NNA ghost voices (primary-channel render only)
        si = seg.sample_idx
        if si < 0 or si >= len(smp_ext):
            continue
        ext   = smp_ext[si]
        smp   = player.samples[si]
        smpf  = raw_pcm[si]
        smp_len = len(smpf)
        if smp_len == 0:
            continue

        le        = min(smp.loop_end if smp.loop_end > smp.loop_start else smp_len, smp_len)
        ls        = min(smp.loop_start, le)
        loop_type = (2 if smp.bidi_loop else 1) if smp.has_loop else 0
        span      = float(le - ls) if le > ls else 1.0

        states = seg.tick_states

        # ── Continuous sample position across all ticks ──────────────────────
        # Use states[0] samp_pos only as the initial anchor; then advance
        # continuously without using subsequent samp_pos approximations.
        current_pos = float(states[0][4])   # only trust tick 0 start

        seg_start_out = int(states[0][0] / tps * SAMPLE_RATE)
        seg_total_out = 0

        # Collect all output chunks for this segment (to apply start fade)
        all_chunks_L = []
        all_chunks_R = []
        all_out_starts = []

        for i in range(len(states)):
            t_abs, freq, vol, pan = states[i][0], states[i][1], states[i][2], states[i][3]   # S3M states carry 7 fields (extra filter cut/res); take the first 4
            if i + 1 < len(states):
                t_next, freq_e, vol_e, pan_e = (states[i+1][0], states[i+1][1],
                                                states[i+1][2], states[i+1][3])
            else:
                t_next = seg.end_tick if seg.end_tick >= 0 else t_abs + 1
                freq_e, vol_e, pan_e = freq, vol, pan

            tick_dur = max(t_next - t_abs, 1)
            n_out    = max(1, int(tick_dur / tps * SAMPLE_RATE))
            out_start = int(t_abs / tps * SAMPLE_RATE)
            if out_start >= total_samples:
                break
            n_out = min(n_out, total_samples - out_start)

            # Sample positions: start at current_pos, advance at freq/sr per sample
            step_s = freq   / SAMPLE_RATE
            step_e = freq_e / SAMPLE_RATE
            # steps[j] = advance for output sample j
            steps = np.linspace(step_s, step_e, n_out, dtype=np.float64)
            # pos[0] = current_pos; pos[j] = current_pos + sum(steps[:j])
            pos = current_pos + np.concatenate([[0.0], np.cumsum(steps[:-1])])

            # Advance current_pos for next tick (continuous, no jump)
            current_pos += float(steps.sum())

            # Loop wrapping
            if loop_type > 0 and le > ls:
                past = pos >= le
                if past.any():
                    rel = (pos - ls) % (2.0 * span)
                    if loop_type == 2:  # bidi
                        wrapped = np.where(rel < span, ls + rel, le - (rel - span))
                    else:               # forward
                        wrapped = ls + (rel % span)
                    pos = np.where(past, wrapped, pos)
                    # keep current_pos in range too
                    cp_rel = (current_pos - ls) % (2.0 * span)
                    if loop_type == 2:
                        current_pos = ls + cp_rel if cp_rel < span else le - (cp_rel - span)
                    else:
                        current_pos = ls + (cp_rel % span)
            elif loop_type == 0:
                pos = np.clip(pos, 0.0, smp_len - 1.001)
                current_pos = min(current_pos, float(smp_len - 1.001))

            # Linear interpolation using guard-extended array
            pos  = np.clip(pos, 0.0, len(ext) - 1.001)
            idx0 = pos.astype(np.int32)
            frac = pos - idx0
            idx1 = np.minimum(idx0 + 1, len(ext) - 1)
            pcm_v = ext[idx0] * (1.0 - frac) + ext[idx1] * frac

            # Volume + pan (per-sample ramp, MikIT noclick)
            vols = np.linspace(vol,   vol_e,   n_out, dtype=np.float64)
            pans = np.linspace(pan,   pan_e,   n_out, dtype=np.float64)

            chunk_L = pcm_v * vols * (1.0 - pans)
            chunk_R = pcm_v * vols * pans

            all_chunks_L.append((out_start, chunk_L))
            all_chunks_R.append((out_start, chunk_R))
            seg_total_out += n_out

        # Apply micro-fade at voice start (first FADE_SAMPLES samples ramp from 0)
        if all_chunks_L:
            os0, c0L = all_chunks_L[0]
            os0, c0R = all_chunks_R[0]
            fade_n = min(FADE_SAMPLES, len(c0L))
            ramp   = np.linspace(0.0, 1.0, fade_n + 1, dtype=np.float64)[1:]
            c0L[:fade_n] *= ramp
            c0R[:fade_n] *= ramp

        # Apply micro-fade at voice end (last FADE_SAMPLES samples ramp to 0)
        if all_chunks_L:
            osN, cNL = all_chunks_L[-1]
            osN, cNR = all_chunks_R[-1]
            fade_n = min(FADE_SAMPLES, len(cNL))
            ramp   = np.linspace(1.0, 0.0, fade_n + 1, dtype=np.float64)[:-1]
            cNL[-fade_n:] *= ramp
            cNR[-fade_n:] *= ramp

        # Mix into output buffers
        for (out_start, chunk_L), (_, chunk_R) in zip(all_chunks_L, all_chunks_R):
            end = out_start + len(chunk_L)
            if end <= total_samples:
                buf_L[out_start:end] += chunk_L
                buf_R[out_start:end] += chunk_R

        n_rendered += 1
        if n_rendered % 500 == 0:
            print(f"  {n_rendered}/{len(segs)} segments...")

    print(f"Rendered {n_rendered} segments.")

    peak = max(np.max(np.abs(buf_L)), np.max(np.abs(buf_R)), 1e-9)
    print(f"Peak: {peak:.4f}")
    if peak > 1.0:
        buf_L /= peak
        buf_R /= peak

    stereo = np.empty(total_samples * 2, dtype=np.float32)
    stereo[0::2] = buf_L.astype(np.float32)
    stereo[1::2] = buf_R.astype(np.float32)

    data_b = stereo.tobytes()
    with open(out_wav, 'wb') as f:
        brate = SAMPLE_RATE * 2 * 4
        f.write(b'RIFF'); f.write(struct.pack('<I', 36 + len(data_b)))
        f.write(b'WAVE')
        f.write(b'fmt '); f.write(struct.pack('<I', 16))
        f.write(struct.pack('<H', 3))          # IEEE float
        f.write(struct.pack('<H', 2))          # stereo
        f.write(struct.pack('<I', SAMPLE_RATE))
        f.write(struct.pack('<I', brate))
        f.write(struct.pack('<H', 8))          # block align
        f.write(struct.pack('<H', 32))
        f.write(b'data'); f.write(struct.pack('<I', len(data_b)))
        f.write(data_b)
    print(f"Wrote {out_wav} ({os.path.getsize(out_wav)//1024//1024}MB)")


if __name__ == '__main__':
    src     = sys.argv[1] if len(sys.argv) > 1 else 'BUTTERFL.XM'
    base    = os.path.splitext(os.path.basename(src))[0]
    out_wav = sys.argv[2] if len(sys.argv) > 2 else f'{base}_python.wav'
    mp3     = os.path.splitext(out_wav)[0] + '.mp3'
    render_all(src, out_wav)
    ret = os.system(f'ffmpeg -y -i "{out_wav}" -codec:a libmp3lame -b:a 192k "{mp3}" 2>&1 | tail -2')
    print(f"Done → {mp3}")
