#!/usr/bin/env python3
"""
symmod2it.py — Symphonie / Symphonie Pro SymMOD → Impulse Tracker (.it) converter.

    python symmod2it.py IN.SymMOD [OUT.it]

Format source of truth: OpenMPT's soundlib/Load_symmod.cpp (Devin Acker / OpenMPT
Devs).  This tool ports that loader's parsing (chunk stream, PACK RLE, delta-coded
samples, instrument/position/sequence/event structs) and its MAPPING decisions
(per-line volume → channel-volume Mxx, stereo instrument pairs on hard-panned
channel pairs, C5Speed=40460 tuning, load-time sample processing: reverse/invert,
Symphonie highpass/lowpass, volume fade, resonant filter sweep, normalization,
hard-knee over-amplification, sustain-loop unrolling) onto a *vanilla* IT 2.14
subset (samples-only / instrument-less, uncompressed signed PCM, standard packed
patterns) so the result plays in mikIT (C++ and Python ports) as well as in
libopenmpt.

Deliberate approximations vs OpenMPT (documented divergences):
  * StopSample/ContSample (pause/resume, OpenMPT: VOLCMD_PLAYCONTROL) are mapped
    to volume-column mute/unmute of the ringing voice (v00 / v64).  A muted
    one-shot keeps advancing silently instead of pausing, so a very long pause
    can eat its tail; looped samples resume seamlessly (position differs by the
    pause length, which is inaudible for steady loops).
  * KeyOff on sustain instruments (OpenMPT: offset-to-cue) becomes a note cut.
  * SetPitch / AddHalfTone (OpenMPT: CMD_TONEPORTA_DURATION) become note + GFF
    (fast tone portamento).
  * Filter / DSPEcho / DSPDelay events (OpenMPT: Zxx MIDI macros driving a
    built-in echo plugin) are dropped — DSP is not representable in plain IT.
  * Symphonie's fractional tempo (1.24 × tempo value) is rounded to the nearest
    integer BPM for the IT header.
  * No "+++" separators between Symphonie sequences (they would truncate some
    consumers' song-length logic); sequences are simply concatenated.
"""

import os
import struct
import sys

import numpy as np

# ──────────────────────────────────────────────────────────────────────────────
# Chunk / PACK decoding (port of DecodeSymChunk / DecodeSample8 / DecodeSample16)
# ──────────────────────────────────────────────────────────────────────────────

CHUNK_NAMES = {
    -1: 'NumChannels', -2: 'TrackLength', -3: 'PatternSize', -4: 'NumInstruments',
    -5: 'EventSize', -6: 'Tempo', -7: 'ExternalSamples',
    -10: 'PositionList', -11: 'SampleFile', -12: 'EmptySample',
    -13: 'PatternEvents', -14: 'InstrumentList', -15: 'Sequences',
    -16: 'InfoText', -17: 'SamplePacked', -18: 'SamplePacked16',
    -19: 'InfoType', -20: 'InfoBinary', -21: 'InfoString',
    10: 'SampleBoost', 11: 'StereoDetune', 12: 'StereoPhase',
}
SIMPLE_VALUE_TAGS = {-1, -2, -3, -4, -5, -6, -7, 10, 11, 12}


def decode_pack(payload):
    """DecodeSymChunk: 'PACK\\xFF\\xFF' + u32be unpacked length + RLE stream.
    Types: 0 = copy len raw bytes, 1 = repeat dword len times, 2 = dword twice,
    3 = len zero bytes, 0xFF = end.  Non-PACK payloads pass through unchanged."""
    if len(payload) < 10 or payload[:6] != b'PACK\xff\xff':
        return bytes(payload)
    unpacked_len = struct.unpack_from('>I', payload, 6)[0]
    out = bytearray(unpacked_len)
    offset, remain = 0, unpacked_len
    pos, n = 10, len(payload)
    while pos < n:
        t = payload[pos]; pos += 1
        if t == 0:                                   # copy raw bytes
            if pos >= n: break
            ln = payload[pos]; pos += 1
            if remain >= ln and pos + ln <= n:
                out[offset:offset + ln] = payload[pos:pos + ln]
                pos += ln; offset += ln; remain -= ln
            else:
                break
        elif t == 1:                                 # dword × len
            if pos >= n: break
            ln = payload[pos]; pos += 1
            if remain >= ln * 4 and pos + 4 <= n:
                out[offset:offset + ln * 4] = payload[pos:pos + 4] * ln
                pos += 4; offset += ln * 4; remain -= ln * 4
            else:
                break
        elif t == 2:                                 # dword twice
            if remain >= 8 and pos + 4 <= n:
                out[offset:offset + 8] = payload[pos:pos + 4] * 2
                pos += 4; offset += 8; remain -= 8
            else:
                break
        elif t == 3:                                 # zero bytes
            if pos >= n: break
            ln = payload[pos]; pos += 1
            if remain >= ln:
                offset += ln; remain -= ln
            else:
                break
        elif t == 0xFF:                              # -1: done
            break
        else:                                        # error
            break
    if remain:
        # OpenMPT discards short chunks entirely
        return b''
    return bytes(out)


def decode_sample8(data):
    """DecodeSample8: delta-decode the whole (already RLE-unpacked) hunk."""
    arr = np.frombuffer(data, np.uint8)
    return np.cumsum(arr, dtype=np.uint8).tobytes()


def decode_sample16(data):
    """DecodeSample16: per-4096-byte block, first 2048 delta bytes are the LSBs,
    next 2048 the MSBs (the delta accumulator carries over from the LSB run into
    the MSB run).  Output within a block is big-endian int16.  A trailing
    partial block is left untouched (exactly like OpenMPT)."""
    d = bytearray(data)
    n_blocks = len(d) // 4096
    for b in range(n_blocks):
        off = b * 4096
        blk = np.frombuffer(bytes(d[off:off + 4096]), np.uint8)
        dec = np.cumsum(blk, dtype=np.uint8)         # one continuous accumulator
        buf = bytearray(4096)
        buf[1::2] = dec[:2048].tobytes()             # LSBs
        buf[0::2] = dec[2048:].tobytes()             # MSBs
        d[off:off + 4096] = buf
    return bytes(d)


# ──────────────────────────────────────────────────────────────────────────────
# Sample file parsing (ports of ReadWAVSample / ReadIFFSample / ReadRawSymSample)
# Returns (int16 numpy array of shape [frames, channels], src_is_16bit)
# ──────────────────────────────────────────────────────────────────────────────

def parse_sample_file(raw):
    if raw[:4] == b'RIFF' and raw[8:12] == b'WAVE':
        return _parse_wav(raw)
    if raw[:4] == b'FORM' and raw[8:12] in (b'AIFF', b'AIFC'):
        return _parse_aiff(raw)
    if raw[:4] == b'FORM' and raw[8:12] in (b'8SVX', b'16SV'):
        return _parse_iff(raw)
    if raw[:7] == b'MAESTRO':
        stereo = struct.unpack_from('>I', raw, 12)[0] == 0
        body = raw[24:]
        nch = 2 if stereo else 1
        n = len(body) // (2 * nch)
        pcm = np.frombuffer(body[:n * 2 * nch], '>i2').astype(np.int16)
        return pcm.reshape(-1, nch), True
    if raw[:4] == b'16BT':
        body = bytearray(raw)
        body[0:4] = b'\x00\x00\x00\x00'              # Symphonie anti-click zeroing
        n = len(body) // 2
        pcm = np.frombuffer(bytes(body[:n * 2]), '>i2').astype(np.int16)
        return pcm.reshape(-1, 1), True
    # raw 8-bit signed mono
    pcm = np.frombuffer(raw, np.int8).astype(np.int16)
    return pcm.reshape(-1, 1), False


def _parse_wav(raw):
    pos, fmt, data = 12, None, None
    while pos + 8 <= len(raw):
        cid = raw[pos:pos + 4]
        sz = struct.unpack_from('<I', raw, pos + 4)[0]
        body = raw[pos + 8:pos + 8 + sz]
        if cid == b'fmt ' and len(body) >= 16:
            fmt = struct.unpack_from('<HHIIHH', body, 0)
        elif cid == b'data':
            data = body
        pos += 8 + sz + (sz & 1)
    if fmt is None or data is None:
        raise ValueError('WAV sample without fmt/data chunk')
    tag, nch, _rate, _, _, bits = fmt
    if tag not in (1, 0xFFFE) or nch not in (1, 2) or bits not in (8, 16):
        raise ValueError(f'unsupported WAV: fmt={tag} ch={nch} bits={bits}')
    if bits == 16:
        n = len(data) // (2 * nch)
        pcm = np.frombuffer(data[:n * 2 * nch], '<i2').astype(np.int16)
        return pcm.reshape(-1, nch), True
    n = len(data) // nch
    pcm = (np.frombuffer(data[:n * nch], np.uint8).astype(np.int16) - 128)
    return pcm.reshape(-1, nch), False


def _parse_aiff(raw):
    """FORM/AIFF: COMM (channels, frames, bits) + SSND (offset/blockSize + BE PCM)."""
    pos, comm, ssnd = 12, None, None
    while pos + 8 <= len(raw):
        cid = raw[pos:pos + 4]
        sz = struct.unpack_from('>I', raw, pos + 4)[0]
        body = raw[pos + 8:pos + 8 + sz]
        if cid == b'COMM' and len(body) >= 18:
            nch, frames, bits = struct.unpack_from('>HIH', body, 0)
            comm = (nch, frames, bits)
        elif cid == b'SSND' and len(body) >= 8:
            off = struct.unpack_from('>I', body, 0)[0]
            ssnd = body[8 + off:]
        pos += 8 + sz + (sz & 1)
    if comm is None or ssnd is None:
        raise ValueError('AIFF sample without COMM/SSND chunk')
    nch, frames, bits = comm
    if nch not in (1, 2) or bits not in (8, 16):
        raise ValueError(f'unsupported AIFF: ch={nch} bits={bits}')
    if bits == 16:
        n = min(frames, len(ssnd) // (2 * nch))
        pcm = np.frombuffer(ssnd[:n * 2 * nch], '>i2').astype(np.int16)
        return pcm.reshape(-1, nch), True
    n = min(frames, len(ssnd) // nch)
    pcm = np.frombuffer(ssnd[:n * nch], np.int8).astype(np.int16)
    return pcm.reshape(-1, nch), False


def _parse_iff(raw):
    kind = raw[8:12]
    pos, body, nch = 12, None, 1
    while pos + 8 <= len(raw):
        cid = raw[pos:pos + 4]
        sz = struct.unpack_from('>I', raw, pos + 4)[0]
        chunk = raw[pos + 8:pos + 8 + sz]
        if cid == b'BODY':
            body = chunk
        elif cid == b'CHAN' and len(chunk) >= 4:
            if struct.unpack_from('>I', chunk, 0)[0] == 6:
                nch = 2
        pos += 8 + sz + (sz & 1)
    if body is None:
        raise ValueError('IFF sample without BODY')
    if kind == b'16SV':
        n = len(body) // (2 * nch)
        pcm = np.frombuffer(body[:n * 2 * nch], '>i2').astype(np.int16)
        # IFF stereo is block-planar (all L then all R)
        if nch == 2:
            half = n
            pcm = np.column_stack([pcm[:half], pcm[half:2 * half]])
            return pcm, True
        return pcm.reshape(-1, 1), True
    pcm = np.frombuffer(body, np.int8).astype(np.int16)
    if nch == 2:
        half = len(pcm) // 2
        return np.column_stack([pcm[:half], pcm[half:2 * half]]), False
    return pcm.reshape(-1, 1), False


# ──────────────────────────────────────────────────────────────────────────────
# Symphonie structures
# ──────────────────────────────────────────────────────────────────────────────

# SymEvent commands
KEY_ON, VOL_SLIDE_UP, VOL_SLIDE_DOWN, PITCH_SLIDE_UP, PITCH_SLIDE_DOWN, \
    REPLAY_FROM, FROM_AND_PITCH, SET_FROM_ADD, FROM_ADD, SET_SPEED_CMD, \
    ADD_PITCH, ADD_VOLUME, TREMOLO_CMD, VIBRATO_CMD, SAMPLE_VIB, \
    PITCH_SLIDE_TO, RETRIG_CMD, EMPHASIS, ADD_HALF_TONE, CV_CMD, CV_ADD = range(21)
FILTER_CMD, DSP_ECHO, DSP_DELAY = 23, 24, 25

# SymEvent special volumes
V_STOP_SAMPLE, V_CONT_SAMPLE, V_START_SAMPLE, V_KEY_OFF = 254, 253, 252, 251
V_SPEED_DOWN, V_SPEED_UP, V_SET_PITCH = 250, 249, 248
V_PITCH_UP, V_PITCH_DOWN, V_PITCH_UP2, V_PITCH_DOWN2, V_PITCH_UP3, V_PITCH_DOWN3 = \
    247, 246, 245, 244, 243, 242
V_VOL_COMMAND = 200

# SymInstrument types / channels / flags
T_SILENT, T_KILL, T_NORMAL, T_LOOP, T_SUSTAIN = -8, -4, 0, 4, 8
CH_MONO, CH_STEREO_L, CH_STEREO_R, CH_LINE_SRC = 0, 1, 2, 3
SF_PLAY_REVERSE, SF_AS_QUEUE, SF_MIRROR_X, SF_IS_16BIT, SF_NEW_LOOP = 1, 2, 4, 8, 16
IF_NO_TRANSPOSE, IF_NO_DSP, IF_SYNC_PLAY = 1, 2, 4


class SymInstrument:
    def __init__(self, blob):
        self.raw = blob
        self.is_virtual = blob[:4] == b'ViRT'
        self.name = '' if self.is_virtual else \
            blob[:128].split(b'\0')[0].decode('latin-1', errors='replace')
        self.type = struct.unpack_from('>b', blob, 128)[0]
        (self.loop_start_high, self.loop_len_high, self.num_repetitions,
         self.channel, _d1, self.volume) = blob[129:135]
        self.finetune, self.transpose = struct.unpack_from('>bb', blob, 138)
        self.sample_flags = blob[140]
        self.filter = struct.unpack_from('>b', blob, 141)[0]
        self.inst_flags = blob[142]
        self.downsample = blob[143]
        self.loop_start_fine, self.loop_len_fine = struct.unpack_from('>HH', blob, 150)
        self.filter_flags = blob[160]
        self.num_filter_points = blob[161]
        self.filter_points = [(blob[162 + 2 * i], blob[163 + 2 * i]) for i in range(4)]
        self.vol_fade_flag, self.vol_fade_from, self.vol_fade_to = blob[170:173]
        # ViRT header (SymVirtualHeader): id, zero, filler, version, mixInfo,
        # filler2, eos, numEvents, maxEvents, eventSize
        self.virt_version = struct.unpack_from('>H', blob, 6)[0]
        self.virt_num_events = struct.unpack_from('>H', blob, 14)[0]
        self.virt_event_size = struct.unpack_from('>H', blob, 18)[0]
        self.virt_valid = (self.is_virtual and blob[4] == 0
                           and self.virt_version <= 1
                           and struct.unpack_from('>H', blob, 12)[0] == 0
                           and struct.unpack_from('>H', blob, 16)[0] == 20)
        # SymVirtualHeader::IsVirtual / IsTranswave
        self.is_virt_inst = (self.virt_valid and self.virt_version == 0
                             and self.virt_num_events <= 20
                             and self.virt_event_size == 4)
        self.is_transwave = (self.virt_valid and self.virt_version == 1
                             and self.virt_num_events == 2
                             and self.virt_event_size == 10)
        # 20 note events at offset 20 (SymEvent each)
        self.virt_events = []
        for e in range(20):
            o = 20 + e * 4
            self.virt_events.append(SymEvent(
                blob[o], struct.unpack_from('>b', blob, o + 1)[0],
                blob[o + 2], blob[o + 3]))
        # 2 transwave points at offset 20 (u16 sourceIns, u16 volume,
        # u32 loopStart, u32 loopLen, u32 padding)
        self.transwave_points = [struct.unpack_from('>HHIII', blob, 20 + i * 16)[:4]
                                 for i in range(2)]

    @property
    def is_empty(self):
        return self.raw[0] == 0 or self.type < 0


class SymPosition:
    def __init__(self, blob):
        (self.loop_num, self.loop_count, self.pattern, self.start,
         self.length, self.speed) = struct.unpack_from('>HHHHHH', blob, 4)
        self.transpose, self.events_per_line = struct.unpack_from('>hH', blob, 16)

    def key(self):
        # OpenMPT dedup key (operator<)
        return (self.pattern, self.start, self.length, self.transpose, self.speed)


class SymSequence:
    def __init__(self, blob):
        self.start, self.length, self.loop = struct.unpack_from('>HHH', blob, 0)
        self.info, self.transpose = struct.unpack_from('>hh', blob, 6)


class SymEvent:
    __slots__ = ('command', 'note', 'param', 'inst')

    def __init__(self, command=0, note=-1, param=0, inst=0):
        self.command, self.note, self.param, self.inst = command, note, param, inst


# ──────────────────────────────────────────────────────────────────────────────
# Sample processing (port of SymInstrument::ConvertToMPT + GetSampleLoop)
# ──────────────────────────────────────────────────────────────────────────────

def _trunc_div(a, b):
    """C-style truncating integer division on numpy int arrays."""
    q = np.abs(a) // b
    return np.where(a < 0, -q, q)


def get_sample_loop(ins, length, data16):
    """Port of SymInstrument::GetSampleLoop.  `data16` is the mono int16 view
    used only for the legacy FindLoopEnd scan (None disables the scan)."""
    if ins.type not in (T_LOOP, T_SUSTAIN):
        return 0, 0
    loop_start = min(ins.loop_start_high, 100)
    loop_len = min(ins.loop_len_high, 100)
    if ins.sample_flags & SF_NEW_LOOP:
        loop_start = (loop_start << 16) + ins.loop_start_fine
        loop_len = (loop_len << 16) + ins.loop_len_fine
        loop_scale = length / (100 << 16)
        loop_start = min(length, int(loop_start * loop_scale))
        loop_len = min(length - loop_start, int(loop_len * loop_scale))
    elif data16 is not None and length > 0:
        # Order of operations straight from Symphonie's UpdateRecalcLoop
        loop_start = ((loop_start << 7) // 100) * (length >> 7)
        loop_len = min(length - loop_start, ((loop_len << 7) // 100) * (length >> 7))
        # FindLoopEnd: scan backwards until sample value is near the loop start's
        threshold = 6 * 256                          # 16-bit domain
        val_at_start = int(data16[loop_start]) if loop_start < length else 0
        end = loop_start + loop_len
        while loop_len:
            if end < length and abs(int(data16[end]) - val_at_start) < threshold:
                break
            end -= 1
            loop_len -= 1
    return loop_start, loop_len


def process_sample(ins, data):
    """Apply Symphonie's load-time sample processing to a mono int16 numpy array.
    Returns (processed int16 array, loop_start, loop_len, gvl, c5speed,
             loop_enabled)."""
    length = len(data)
    loop_start, loop_len = get_sample_loop(ins, length, data if length else None)
    loop_enabled = ins.type == T_LOOP and loop_len > 0

    # Volume: 0-199, default 100.  <100 → quieter; >100 → hard-knee compression.
    vol = ins.volume
    eff_vol = (min(vol, 100) * 128 // 100) if 0 < vol < 200 else 128
    # OpenMPT splits eff_vol between sample gvol (max(e,64)/2) and instrument
    # gvol (min(e,64)); in samples-only IT the product folds to GvL = e/2.
    gvl = max(0, min(64, (eff_vol + 1) // 2))

    # Tuning: 40460 Hz base, transposed by instrument fields
    c5speed = int(round(40460.0 * 2.0 ** (
        -ins.downsample + ins.transpose / 12.0 + ins.finetune / (128.0 * 12.0))))

    if length == 0:
        return data, loop_start, loop_len, gvl, c5speed, loop_enabled

    a = data.astype(np.int32)

    if ins.sample_flags & SF_PLAY_REVERSE:
        a = a[::-1].copy()
    if ins.sample_flags & SF_MIRROR_X:
        a = ~a                                        # OpenMPT InvertSample

    do_vol_fade = (ins.vol_fade_flag == 2 and ins.vol_fade_from <= 100
                   and ins.vol_fade_to <= 100)

    # Highpass: mix = (sample - mix/2)/2, iterated -filter times
    if ins.filter < 0:
        for _ in range(-ins.filter):
            mix = int(a[0])
            out = np.empty_like(a)
            for i in range(len(a)):
                mix = (int(a[i]) - (mix >> 1)) >> 1
                out[i] = mix
            a = out

    # Volume fade
    if do_vol_fade:
        n = len(a)
        amp0 = ins.vol_fade_from << 24
        inc = int(round((ins.vol_fade_to - ins.vol_fade_from) * (1 << 24) / n))
        amps = amp0 + inc * np.arange(n, dtype=np.int64)
        prod = a.astype(np.int64) * amps
        denom = 100 << 24
        a = np.where(prod >= 0, (prod + denom // 2) // denom,
                     -((-prod + denom // 2) // denom)).astype(np.int32)

    # Resonant filter sweep
    if ins.filter_flags != 0:
        n = len(a)
        cutoff = ins.filter_points[0][0] << 23
        reso = ins.filter_points[0][1] << 23
        if ins.num_filter_points > 1:
            cstep = int(round((ins.filter_points[1][0] - ins.filter_points[0][0]) * (1 << 23) / n))
            rstep = int(round((ins.filter_points[1][1] - ins.filter_points[0][1]) * (1 << 23) / n))
        else:
            cstep = rstep = 0
        out_idx = 2 if (ins.filter_flags & 2) else 0  # filterState[highpass]
        f0 = f1 = f2 = 0
        out = np.empty_like(a)
        for i in range(n):
            cur_c = cutoff // (1 << 23)
            cur_r = reso // (1 << 23)
            cutoff += cstep; reso += rstep
            f2 = (int(a[i]) >> 1) - f0
            f1 += (cur_c * f2) >> 8
            f0 += (cur_c * f1) >> 6
            f0 += (cur_r * f0) >> 6
            f0 >>= 2
            v = (f0, f1, f2)[out_idx]
            out[i] = max(-32768, min(32767, v))
        a = out

    # Lowpass: mix = (sample + sample + mix)/3 (C truncating division)
    if ins.filter > 0:
        for _ in range(ins.filter):
            mix = int(a[0])
            out = np.empty_like(a)
            for i in range(len(a)):
                s = int(a[i])
                t = s + s + mix
                mix = t // 3 if t >= 0 else -((-t) // 3)
                out[i] = mix
            a = out

    # Normalize to full 16-bit scale (per mono slot, like OpenMPT post-split)
    peak = int(max(-a.min(initial=0), a.max(initial=0)))
    if 0 < peak < 32767:
        a = _trunc_div(a.astype(np.int64) * 32767, peak).astype(np.int32)

    # Over-amplification with hard-knee compression (volume 101..199)
    if 100 < vol < 200:
        knee = 16384 * (200 - vol) // 100
        knee_inv = 32768 - knee
        v = a.astype(np.int64)
        hi = v > knee
        lo = v < -knee
        mid = ~(hi | lo)
        r = np.empty_like(v)
        r[hi] = _trunc_div((v[hi] - knee) * knee, knee_inv) + knee_inv
        r[lo] = _trunc_div((v[lo] + knee) * knee, knee_inv) - knee_inv
        r[mid] = _trunc_div(v[mid] * knee_inv, knee)
        a = np.clip(r, -32768, 32767).astype(np.int32)

    # Sustain: unroll numRepetitions copies of the loop body
    if ins.type == T_SUSTAIN and ins.num_repetitions > 0 and loop_len > 0:
        reps = ins.num_repetitions
        pre = a[:loop_start + loop_len]
        body = a[loop_start:loop_start + loop_len]
        tail = a[loop_start + loop_len:]
        a = np.concatenate([pre] + [body] * reps + [tail])

    return np.clip(a, -32768, 32767).astype(np.int16), \
        loop_start, loop_len, gvl, c5speed, loop_enabled


# ──────────────────────────────────────────────────────────────────────────────
# Virtual / Transwave rendering (ports of SymVirtualInst::Render and
# SymTranswaveInst::Render).  Both read ALREADY-CONVERTED pass-0 samples
# (processed int16 data + converted C5 speeds), exactly like OpenMPT's pass 1.
# ──────────────────────────────────────────────────────────────────────────────

def _round_half_away(x):
    return int(np.floor(x + 0.5)) if x >= 0 else -int(np.floor(-x + 0.5))


def render_virtual(ins, it_samples, n_slots, sample_boost):
    """SymVirtualInst::Render.  Returns int16 mono array or None on failure.
    Non-queue: all note events mix simultaneously (each source plays once from
    the start at its relative-pitch increment); AsQueue: sources play back to
    back.  Gain per event = 4096*sampleBoost/10000 (int), /numEvents if mixed;
    output = accumulator >> 12 (ConvertFixedPoint<int16,27>), clamped."""
    num_events = ins.virt_num_events
    if num_events < 1 or num_events > 20:
        return None
    events = ins.virt_events[:num_events]
    first = events[0]
    if first.inst >= n_slots:
        return None
    as_queue = bool(ins.sample_flags & SF_AS_QUEUE)

    def slot(e_inst):
        return it_samples.get(e_inst + 1)

    s0 = slot(first.inst)
    c5_0 = s0['c5speed'] if s0 else 0
    rate_factor = 1.0 / max(c5_0, 1)

    # Target length
    tlen = 0
    for ev in (events if as_queue else events[:1]):
        if ev.inst >= n_slots or ev.note < 0:
            continue
        s = slot(ev.inst)
        s_len = len(s['data']) if s else 0
        s_c5 = s['c5speed'] if s else 0
        tlen += _round_half_away(
            s_len * 2.0 ** ((ev.note - first.note) / -12.0) * s_c5 * rate_factor)
    if tlen <= 0:
        return None

    acc = np.zeros(tlen, np.float64)
    last_offset = 0
    for ev in events:
        if ev.inst >= n_slots or ev.note < 0:
            continue
        s = slot(ev.inst)
        finetune = 0
        if V_PITCH_DOWN3 <= ev.param <= V_PITCH_UP:
            finetune = (-4, 4, -2, 2, -1, 1)[ev.param - V_PITCH_DOWN3]
        s_c5 = s['c5speed'] if s else 0
        increment = 2.0 ** ((ev.note - first.note) / 12.0 + finetune / 96.0) \
            * s_c5 * rate_factor
        if increment <= 0:
            continue
        offset = 0
        if as_queue:
            offset = last_offset
            src_len_q = len(s['data']) if s else 0
            last_offset += _round_half_away(src_len_q / increment)
        if s is None or len(s['data']) == 0:
            continue                              # null pCurrentSample: silent
        vol = 4096 * sample_boost // 10000
        if not as_queue:
            vol //= num_events
        src = s['data'].astype(np.float64)
        src_len = len(src)
        n_i = min(max(tlen - offset, 0),
                  int(np.ceil(src_len / increment)) + 1)
        if n_i <= 0:
            continue
        pos = np.arange(n_i, dtype=np.float64) * increment
        valid = pos < src_len
        i0 = np.minimum(pos.astype(np.int64), src_len - 1)
        i1 = np.minimum(i0 + 1, src_len - 1)
        frac = pos - i0
        smp = (src[i0] * (1.0 - frac) + src[i1] * frac) * valid
        acc[offset:offset + n_i] += smp * vol
    out = np.clip(np.floor(acc / 4096.0 + 0.5), -32768, 32767).astype(np.int16)
    return out


def _transwave_convert_loop(point, length):
    """Transwave::ConvertLoop: fixed-point percentage window into the sample."""
    _src, _vol, loop_start, loop_len = point
    scale = length / (100 << 16)
    start = int(scale * min(100 << 16, loop_start))
    ln = int(scale * min(100 << 16, loop_len))
    start = min(start, length)
    return start, min(max(length - start, 0), ln)


def render_transwave(ins, it_samples, n_slots):
    """SymTranswaveInst::Render: morph between two sample loop windows.
    cycleLength = 4*loop1Len; 80 cycles crossfading source1 -> source2 linearly
    over the full output.  Returns int16 mono array or None."""
    p1, p2 = ins.transwave_points
    if p1[0] >= n_slots:
        return None
    s1 = it_samples.get(p1[0] + 1)
    s2 = it_samples.get(p2[0] + 1) if p2[0] < n_slots else None
    len1 = len(s1['data']) if s1 else 0
    len2 = len(s2['data']) if s2 else 0
    loop1_start, loop1_len = _transwave_convert_loop(p1, len1)
    loop2_start, loop2_len = _transwave_convert_loop(p2, len2)
    if loop1_len < 1 or loop1_len > (1 << 26):
        return None
    cycle_len = loop1_len * 4
    cf1 = loop1_len / cycle_len
    cf2 = loop2_len / cycle_len
    tlen = cycle_len * 80

    def interp(s, offs):
        if s is None or len(s['data']) == 0:
            return np.zeros(len(offs))
        d = s['data'].astype(np.float64)
        i0 = np.minimum(offs.astype(np.int64), len(d) - 1)
        i1 = np.minimum(i0 + 1, len(d) - 1)
        frac = offs - i0
        return d[i0] * (1.0 - frac) + d[i1] * frac

    i = np.arange(cycle_len, dtype=np.float64)
    v1 = interp(s1, loop1_start + i * cf1)
    v2 = interp(s2, loop2_start + i * cf2)
    # writeOffset = i + cycle*cycleLength; amp = writeOffset/tlen
    cyc = np.arange(80, dtype=np.float64)[:, None]
    offs = i[None, :] + cyc * cycle_len
    amp = offs / tlen
    grid = v1[None, :] * (1.0 - amp) + v2[None, :] * amp
    out = np.clip(np.floor(grid.reshape(-1) + 0.5), -32768, 32767).astype(np.int16)
    return out


# ──────────────────────────────────────────────────────────────────────────────
# IT cell + pattern conversion (port of the ReadSymMOD pattern loop)
# ──────────────────────────────────────────────────────────────────────────────

# IT effect numbers (1 = 'A' …)
E_A, E_E, E_F, E_G, E_H, E_M, E_N, E_O, E_Q, E_R = 1, 5, 6, 7, 8, 13, 14, 15, 17, 18

NOTE_MIN, NOTE_MAX = 1, 120                          # OpenMPT 1-based note range
NOTE_NONE, NOTE_CUT = 0, 254                         # internal / IT file value


class Cell:
    __slots__ = ('note', 'instr', 'volcmd', 'vol', 'eff', 'par')

    def __init__(self):
        self.note = NOTE_NONE   # 0 = none, 1..120 = note (file byte = note-1), 254 = cut
        self.instr = 0
        self.volcmd = 0         # raw IT volume-column byte + 1 (0 = none)
        self.vol = 0
        self.eff = 0
        self.par = 0

    def clear(self):
        self.note = 0; self.instr = 0; self.volcmd = 0
        self.vol = 0; self.eff = 0; self.par = 0

    def copy_from(self, o):
        self.note, self.instr, self.volcmd = o.note, o.instr, o.volcmd
        self.vol, self.eff, self.par = o.vol, o.eff, o.par

    def set_eff(self, eff, par):
        self.eff, self.par = eff, par & 0xFF

    def set_volbyte(self, v):
        """Set a raw IT volume-column byte (0..212)."""
        self.volcmd = 1
        self.vol = v


class ChnState:
    __slots__ = ('cur_vol_slide', 'cur_vol_slide_amt', 'cur_pitch_slide',
                 'cur_pitch_slide_amt', 'stopped', 'last_note', 'last_inst',
                 'last_vol', 'channel_vol', 'calculated_vol', 'from_add',
                 'retrig_vibrato', 'cur_vibrato', 'retrig_tremolo', 'cur_tremolo',
                 'sample_vib_speed', 'sample_vib_depth', 'tone_porta_amt',
                 'sample_vib_phase', 'retrigger_remain', 'tone_porta_remain')

    def __init__(self):
        self.cur_vol_slide = 0.0
        self.cur_vol_slide_amt = 0.0
        self.cur_pitch_slide = 0.0
        self.cur_pitch_slide_amt = 0.0
        self.stopped = False
        self.last_note = 0
        self.last_inst = 0
        self.last_vol = 64
        self.channel_vol = 100
        self.calculated_vol = 64
        self.from_add = 0
        self.retrig_vibrato = False
        self.cur_vibrato = 0
        self.retrig_tremolo = False
        self.cur_tremolo = 0
        self.sample_vib_speed = 0
        self.sample_vib_depth = 0
        self.tone_porta_amt = 0
        self.sample_vib_phase = 0
        self.retrigger_remain = 0
        self.tone_porta_remain = 0


def clamp(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


# ──────────────────────────────────────────────────────────────────────────────
# Main conversion
# ──────────────────────────────────────────────────────────────────────────────

def convert(in_path, out_path):
    blob = open(in_path, 'rb').read()
    if blob[:4] != b'SymM' or struct.unpack_from('>I', blob, 4)[0] != 1:
        raise ValueError('not a SymMOD file (missing SymM magic / version 1)')

    # ── chunk walk ────────────────────────────────────────────────────────────
    values = {}
    hunks = {}
    sample_chunks = []          # ('file'|'p8'|'p16'|'empty', payload)
    pos = 8
    print('── hunk map ──')
    while pos + 4 <= len(blob):
        tag = struct.unpack_from('>i', blob, pos)[0]; pos += 4
        name = CHUNK_NAMES.get(tag)
        if tag in SIMPLE_VALUE_TAGS:
            val = struct.unpack_from('>I', blob, pos)[0]; pos += 4
            values[name] = val
            print(f'  @{pos-8:08x} {name:16s} = {val}')
        elif tag == -12:                                       # EmptySample
            sample_chunks.append(('empty', b''))
        elif name is not None:
            plen = struct.unpack_from('>I', blob, pos)[0]; pos += 4
            payload = blob[pos:pos + plen]; pos += plen
            un = decode_pack(payload)
            packed = payload[:6] == b'PACK\xff\xff'
            print(f'  @{pos-plen-8:08x} {name:16s} {plen:8d}{" PACK" if packed else "  raw"} -> {len(un)}')
            if tag == -11:
                sample_chunks.append(('file', un))
            elif tag == -17:
                sample_chunks.append(('p8', un))
            elif tag == -18:
                sample_chunks.append(('p16', un))
            elif tag not in hunks:                             # first one wins
                hunks[tag] = un
        else:
            print(f'  @{pos-4:08x} UNKNOWN tag {tag} — ignoring rest of stream')
            break

    num_channels = values.get('NumChannels', 0)
    track_len = values.get('TrackLength', 0)
    tempo_val = min(values.get('Tempo', 100), 800)
    bpm = clamp(int(round(1.24 * tempo_val)), 32, 255)
    if not (0 < num_channels <= 256) or not (0 < track_len <= 1024):
        raise ValueError(f'bad header: channels={num_channels} trackLen={track_len}')

    # ── structures ────────────────────────────────────────────────────────────
    idata = hunks.get(-14, b'')
    instruments = [SymInstrument(idata[i * 256:(i + 1) * 256])
                   for i in range(len(idata) // 256)]
    if len(instruments) >= 256:
        instruments = instruments[:255]
    pdata = hunks.get(-10, b'')
    positions = [SymPosition(pdata[i * 32:(i + 1) * 32]) for i in range(len(pdata) // 32)]
    sdata = hunks.get(-15, b'')
    sequences = [SymSequence(sdata[i * 16:(i + 1) * 16]) for i in range(len(sdata) // 16)]
    edata = hunks.get(-13, b'')
    n_events = len(edata) // 4
    ev_cmd = np.frombuffer(edata[:n_events * 4], np.uint8)[0::4]
    ev_note = np.frombuffer(edata[:n_events * 4], np.int8)[1::4]
    ev_param = np.frombuffer(edata[:n_events * 4], np.uint8)[2::4]
    ev_inst = np.frombuffer(edata[:n_events * 4], np.uint8)[3::4]

    if not instruments:
        raise ValueError('no instruments')
    if not positions or not sequences or n_events == 0:
        raise ValueError('missing positions/sequences/pattern events')

    n_instr = len(instruments)
    print(f'\nchannels={num_channels} trackLen={track_len} tempo={tempo_val} '
          f'(BPM {1.24 * tempo_val:.2f} -> {bpm}) boost={values.get("SampleBoost")}')
    print(f'instruments={n_instr} positions={len(positions)} sequences={len(sequences)} '
          f'events={n_events}')

    # ── sample slot assignment (mirrors OpenMPT's m_nSamples walk) ────────────
    slots = {}                  # 1-based slot -> dict(data=int16 mono, bits16=bool)
    n_samples = 0
    for kind, payload in sample_chunks:
        if n_samples >= len(instruments) and kind != 'empty':
            break               # OpenMPT: if(m_nSamples >= instruments.size()) break
        if kind == 'empty':
            n_samples += 1
            continue
        if kind == 'p8':
            raw = decode_sample8(payload)
        elif kind == 'p16':
            raw = decode_sample16(payload)
        else:
            raw = payload
        n_samples += 1
        slot = n_samples
        try:
            pcm, is16 = parse_sample_file(raw)
        except ValueError as e:
            print(f'  ! sample slot {slot}: {e} — leaving empty')
            continue
        if pcm.shape[1] == 2:
            # stereo: OpenMPT SplitStereo puts LEFT in the new (slot+1), RIGHT stays
            n_samples += 1
            slots[slot] = {'data': pcm[:, 1].copy(), 'bits16': is16}
            slots[slot + 1] = {'data': pcm[:, 0].copy(), 'bits16': is16}
        else:
            slots[slot] = {'data': pcm[:, 0].copy(), 'bits16': is16}
            # exit.symmod misalignment guard: mono sample loaded, but the NEXT
            # instrument is StereoR → leave a blank slot for it
            if slot < len(instruments) and instruments[slot].channel == CH_STEREO_R:
                n_samples += 1

    n_samples = max(n_samples, n_instr)

    # ── per-instrument sample conversion (two passes, like OpenMPT) ──────────
    # Pass 0 converts regular instruments; pass 1 renders virtual/transwave
    # instruments from the already-converted pass-0 samples (chained virtuals
    # resolve in instrument order within pass 1, exactly like the loader).
    sample_boost = clamp(values.get('SampleBoost', 2500), 0, 10000)
    it_samples = {}             # 1-based slot -> dict(data, loop, gvl, c5speed, name)
    inst_to_slot = {}           # 1-based instrument -> sample slot (default identity)
    n_slots_total = n_samples

    def _convert_one(ins, slot_idx, data, name_default=None):
        proc, lst, lln, gvl, c5, loop_on = process_sample(ins, data)
        nm = (name_default if name_default is not None
              else ins.name.rsplit('/', 1)[-1].rsplit(':', 1)[-1][:25])
        it_samples[slot_idx] = {
            'data': proc, 'loop_start': lst, 'loop_len': lln, 'loop': loop_on,
            'gvl': gvl, 'c5speed': c5, 'name': nm,
        }

    for pass_no in (0, 1):
        for ins_idx in range(1, n_instr + 1):
            ins = instruments[ins_idx - 1]
            if ins.is_empty:
                continue
            if ins.virt_valid != (pass_no == 1):
                continue
            if ins.is_virt_inst:
                first_source = ins.virt_events[0].inst
                rendered = render_virtual(ins, it_samples, n_slots_total, sample_boost)
                if rendered is not None:
                    if first_source < len(instruments):
                        ins.downsample = (ins.downsample +
                                          instruments[first_source].downsample) & 0xFF
                    _convert_one(ins, ins_idx, rendered, 'Virtual')
                else:
                    # OpenMPT: the instrument falls back to the first source's
                    # sample (and re-runs ConvertToMPT on it with THIS
                    # instrument's settings — mirrored, incl. the overwrite).
                    src_slot = first_source + 1
                    if src_slot <= n_slots_total:
                        inst_to_slot[ins_idx] = src_slot
                        src = it_samples.get(src_slot)
                        print(f'  ! instrument {ins_idx}: virtual render failed'
                              f' -> mapped to source sample {src_slot}')
                        if src is not None:
                            _convert_one(ins, src_slot, src['data'], src['name'])
                continue
            if ins.is_transwave:
                rendered = render_transwave(ins, it_samples, n_slots_total)
                if rendered is not None:
                    # Transwave plays an octave lower but is 4x oversampled,
                    # so effectively an octave higher (loader: transpose += 12)
                    ins.transpose = ((ins.transpose + 12 + 128) & 0xFF) - 128
                    _convert_one(ins, ins_idx, rendered, 'Transwave')
                else:
                    print(f'  ! instrument {ins_idx}: transwave render failed -> silent')
                continue
            if ins.virt_valid:
                print(f'  ! instrument {ins_idx}: unrecognized ViRT variant -> silent')
                continue
            slot = slots.get(ins_idx)
            if slot is None:
                continue
            data = slot['data']
            # Symphonie works in 16-bit once any filtering applies; we promote
            # all 8-bit sources by x256 (identical scale to OpenMPT's convert).
            if not slot['bits16']:
                data = data.astype(np.int16) * 256
            _convert_one(ins, ins_idx, data)

    used_slots = max(it_samples) if it_samples else 0
    print(f'sample slots written: {sorted(it_samples)} (SmpNum={used_slots})')
    if inst_to_slot:
        print(f'instrument->slot fallbacks: {inst_to_slot}')

    # ── pattern conversion ────────────────────────────────────────────────────
    pattern_size = num_channels * track_len
    num_src_patterns = n_events // pattern_size
    n_out_ch = min(num_channels, 64)

    it_patterns = []            # list of [rows][n_out_ch] Cell
    pattern_map = {}            # SymPosition.key() -> pattern index
    order = []

    chn_states = [ChnState() for _ in range(n_out_ch)]

    def event_at(idx):
        if 0 <= idx < n_events:
            return SymEvent(int(ev_cmd[idx]), int(ev_note[idx]),
                            int(ev_param[idx]), int(ev_inst[idx]))
        return SymEvent()

    def is_global(e):
        if e.command in (SET_SPEED_CMD, DSP_ECHO, DSP_DELAY):
            return True
        return e.command == KEY_ON and e.param in (V_SPEED_UP, V_SPEED_DOWN)

    first_speed = None

    for seq in sequences:
        if seq.info == 1:
            continue
        if seq.info == -1:
            break
        if (seq.start >= len(positions) or seq.length > len(positions)
                or seq.length == 0 or len(positions) - seq.length < seq.start):
            continue
        seq_positions = positions[seq.start:seq.start + seq.length]
        # NOTE: no '+++' separators between sequences (see module docstring)

        for spos in seq_positions:
            spos.transpose += seq.transpose
            key = spos.key()
            if key in pattern_map:
                pat_idx = pattern_map[key]
            else:
                rows = max(1, spos.length)
                pat = [[Cell() for _ in range(n_out_ch)] for _ in range(rows)]
                pat_idx = len(it_patterns)
                it_patterns.append(pat)
                pattern_map[key] = pat_idx

                if spos.pattern < num_src_patterns and spos.start < track_len:
                    _convert_position(pat, spos, instruments, chn_states,
                                      event_at, is_global, num_channels, n_out_ch,
                                      track_len, it_samples, inst_to_slot)
                # Row-0 speed (EffectWriter Row(0).RetryNextRow())
                _write_speed(pat, int(spos.speed) & 0xFF)
                if first_speed is None:
                    first_speed = clamp(int(spos.speed), 1, 255)

            order.extend([pat_idx] * max(spos.loop_num, 1))
            spos.transpose -= seq.transpose

    if first_speed is None:
        first_speed = 4
    print(f'patterns={len(it_patterns)} orders={len(order)} '
          f'initial speed={first_speed} tempo={bpm}')

    # ── compact sample slots ──────────────────────────────────────────────────
    # Symphonie leaves holes in the sample table (empty instrument slots).
    # Renumber the used slots contiguously and remap pattern instrument bytes:
    # audibly identical, but keeps downstream tools happy that index samples
    # compactly (mod_player's VQ encoder chokes on sparse slot tables).
    remap = {old: new + 1 for new, old in enumerate(sorted(it_samples))}
    silent_slot = [None]        # lazily-created target for dataless instruments
    def _remap_instr(v):
        if v == 0:
            return 0
        v = inst_to_slot.get(v, v)      # virtual-fallback indirection
        if v in remap:
            return remap[v]
        if silent_slot[0] is None:
            silent_slot[0] = len(remap) + 1
        return silent_slot[0]
    for pat in it_patterns:
        for row_cells in pat:
            for cell in row_cells:
                if cell.instr:
                    cell.instr = _remap_instr(cell.instr)
    it_samples = {remap[old]: s for old, s in it_samples.items()}
    if silent_slot[0] is not None:
        it_samples[silent_slot[0]] = {
            'data': np.zeros(2, np.int16), 'loop_start': 0, 'loop_len': 0,
            'loop': False, 'gvl': 0, 'c5speed': 40460, 'name': 'silent',
        }
    used_slots = max(it_samples)
    print(f'compacted sample slots -> 1..{used_slots}')
    # machine-readable instrument map (SymMOD 1-based instrument -> IT sample no.)
    inst_map = {}
    for i in range(1, n_instr + 1):
        s = inst_to_slot.get(i, i)
        if s in remap:
            inst_map[i] = remap[s]
    print('INSTMAP', ';'.join(f'{k}:{v}' for k, v in sorted(inst_map.items())))

    # ── write .it ─────────────────────────────────────────────────────────────
    title = os.path.splitext(os.path.basename(in_path))[0][:25]
    message = hunks.get(-16, b'')
    _write_it(out_path, title, order, it_samples, used_slots, it_patterns,
              n_out_ch, first_speed, bpm, num_channels, message)
    print(f'wrote {out_path} ({os.path.getsize(out_path)} bytes)')


def _convert_position(pat, spos, instruments, chn_states, event_at, is_global,
                      num_channels, n_out_ch, track_len, it_samples, inst_to_slot):
    """Port of the per-position event conversion loop from ReadSymMOD."""
    pattern_speed = int(spos.speed) & 0xFF
    if pattern_speed == 0:
        pattern_speed = 4
    pattern_size = num_channels * track_len
    src = spos.pattern * pattern_size + spos.start * num_channels

    sync_play_command = Cell()

    for row in range(spos.length):
        row_cells = pat[row] if row < len(pat) else None
        if row_cells is None:
            break
        apply_sync_play = False
        for chn in range(num_channels):
            event = event_at(src)
            src += 1
            if chn >= n_out_ch:
                continue
            m = row_cells[chn]
            st = chn_states[chn]

            # note mapping: Symphonie note + 25 (OpenMPT 1-based; IT byte = -1)
            note = event.note + 25 if 0 <= event.note <= 84 else -1
            orig_inst = event.inst
            mapped_inst = 0
            if orig_inst < len(instruments):
                mapped_inst = orig_inst + 1
                if not (instruments[orig_inst].inst_flags & IF_NO_TRANSPOSE) and note >= 0:
                    note = clamp(note + spos.transpose, NOTE_MIN, NOTE_MAX)

            # If we duplicated a stereo channel here but the event is non-empty,
            # remove the duplicate again
            if (m.note != NOTE_NONE
                    and (event.command != KEY_ON or event.note != -1
                         or event.inst != 0 or event.param != 0)
                    and 0 < m.instr <= len(instruments)
                    and instruments[m.instr - 1].channel == CH_STEREO_R):
                m.clear()

            if apply_sync_play:
                apply_sync_play = False
                m.copy_from(sync_play_command)
                if m.eff == 0 and st.calculated_vol != chn_states[chn - 1].calculated_vol:
                    st.calculated_vol = chn_states[chn - 1].calculated_vol
                    m.set_eff(E_M, st.calculated_vol & 0xFF)
                if not is_global(event):
                    continue

            apply_volume = False
            cmd = event.command

            if cmd == KEY_ON:
                if event.param > V_VOL_COMMAND:
                    p = event.param
                    if p == V_STOP_SAMPLE:
                        # OpenMPT: VOLCMD_PLAYCONTROL pause.  Vanilla-IT
                        # approximation: mute the ringing voice (v00); a later
                        # note or v64 makes the channel audible again.
                        m.set_volbyte(0)
                        st.stopped = True
                    elif p == V_CONT_SAMPLE:
                        m.set_volbyte(64)
                        st.stopped = False
                    elif p == V_KEY_OFF:
                        # OpenMPT: offset-to-cue (sustain exit).  Approximation:
                        # note cut.
                        if m.note == NOTE_NONE:
                            m.note = NOTE_CUT
                    elif p == V_SPEED_DOWN:
                        if pattern_speed > 1:
                            pattern_speed -= 1
                            m.set_eff(E_A, pattern_speed)
                    elif p == V_SPEED_UP:
                        if pattern_speed < 0xFF:
                            pattern_speed += 1
                            m.set_eff(E_A, pattern_speed)
                    elif p == V_SET_PITCH:
                        st.last_note = note
                        if mapped_inst == st.last_inst and note >= NOTE_MIN:
                            m.note = note
                            m.set_eff(E_G, 0xFF)     # ~instant tone porta
                            st.cur_pitch_slide = 0.0
                            st.tone_porta_remain = 0
                            st.retrig_vibrato = st.retrig_tremolo = True
                    elif p == V_PITCH_UP:
                        m.set_eff(E_F, 0xF2)
                    elif p == V_PITCH_DOWN:
                        m.set_eff(E_E, 0xF2)
                    elif p == V_PITCH_UP2:
                        m.set_eff(E_F, 0xF4)
                    elif p == V_PITCH_DOWN2:
                        m.set_eff(E_E, 0xF4)
                    elif p == V_PITCH_UP3:
                        m.set_eff(E_F, 0xF8)
                    elif p == V_PITCH_DOWN3:
                        m.set_eff(E_E, 0xF8)
                else:
                    if event.note >= 0 or event.param < 100:
                        if event.note >= 0:
                            m.note = st.last_note = note
                            m.instr = st.last_inst = mapped_inst
                            st.cur_pitch_slide = 0.0
                            st.tone_porta_remain = 0
                            st.retrig_vibrato = st.retrig_tremolo = True
                        if event.param > 0:
                            st.last_vol = int(event.param * 0.64 + 0.5)
                            if st.cur_vol_slide != 0:
                                apply_volume = True
                            st.cur_vol_slide = 0.0

                new_vol = (st.last_vol * st.channel_vol + 50) // 100
                if apply_volume or st.calculated_vol != new_vol:
                    st.calculated_vol = new_vol
                    m.set_eff(E_M, new_vol & 0xFF)

                # Key-On with a StereoL instrument plays on both channels
                if (event.note > 0 and chn < n_out_ch - 1 and chn % 2 == 0
                        and orig_inst < len(instruments)
                        and instruments[orig_inst].channel == CH_STEREO_L):
                    nxt = row_cells[chn + 1]
                    nxt.copy_from(m)
                    if nxt.instr:
                        nxt.instr += 1
                    ns = chn_states[chn + 1]
                    ns.last_vol = st.last_vol
                    ns.cur_vol_slide = st.cur_vol_slide
                    ns.cur_vol_slide_amt = st.cur_vol_slide_amt
                    ns.cur_pitch_slide = st.cur_pitch_slide
                    ns.cur_pitch_slide_amt = st.cur_pitch_slide_amt
                    ns.retrigger_remain = st.retrigger_remain

            elif cmd == VOL_SLIDE_UP:
                st.cur_vol_slide_amt = 0.0
                st.cur_vol_slide = event.param * 0.0333
            elif cmd == VOL_SLIDE_DOWN:
                st.cur_vol_slide_amt = 0.0
                st.cur_vol_slide = event.param * -0.0333
            elif cmd == TREMOLO_CMD:
                speed = min(15, event.inst >> 3)
                depth = min(15, event.param >> 3)
                st.cur_tremolo = (speed << 4) | depth
                if st.cur_tremolo:
                    st.retrig_tremolo = True
                else:
                    m.set_eff(E_R, 0)
            elif cmd == PITCH_SLIDE_UP:
                st.cur_pitch_slide_amt = 0.0
                st.cur_pitch_slide = event.param * 0.0333
                st.tone_porta_remain = 0
            elif cmd == PITCH_SLIDE_DOWN:
                st.cur_pitch_slide_amt = 0.0
                st.cur_pitch_slide = event.param * -0.0333
                st.tone_porta_remain = 0
            elif cmd == PITCH_SLIDE_TO:
                if note >= 0 and event.param > 0:
                    distance = abs((note - st.last_note) * 32)
                    st.cur_pitch_slide = 0.0
                    m.note = st.last_note = note
                    st.tone_porta_amt = min(255, distance // (2 * event.param))
                    m.set_eff(E_G, st.tone_porta_amt)
                    st.tone_porta_remain = distance - min(
                        distance, st.tone_porta_amt * (pattern_speed - 1))
            elif cmd == VIBRATO_CMD:
                speed = min(15, event.inst >> 3)
                depth = min(15, event.param)
                st.cur_vibrato = (speed << 4) | depth
                if st.cur_vibrato:
                    st.retrig_vibrato = True
                else:
                    m.set_eff(E_H, 0)
            elif cmd == ADD_HALF_TONE:
                st.last_note = clamp(st.last_note + event.param, NOTE_MIN, NOTE_MAX)
                m.note = st.last_note
                m.set_eff(E_G, 0xFF)                 # ~instant tone porta
                st.tone_porta_remain = 0
            elif cmd in (FILTER_CMD, DSP_ECHO, DSP_DELAY):
                pass                                  # DSP dropped (no Zxx macros)
            elif cmd == RETRIG_CMD:
                if event.param >= 1:
                    m.set_eff(E_Q, min(15, event.inst + 1))
                    st.retrigger_remain = event.param * (event.inst + 1)
            elif cmd == SET_SPEED_CMD:
                pattern_speed = event.param if event.param else 4
                m.set_eff(E_A, pattern_speed)
            elif cmd == EMPHASIS or cmd == ADD_VOLUME or cmd == ADD_PITCH or cmd == CV_ADD:
                pass
            elif cmd == CV_CMD:
                if event.note in (0, 4):
                    pan = event.inst if event.note == 4 else 128
                    vol = min(event.param, 100)
                    vol_l = vol * min(128, 256 - pan) // 128
                    vol_r = vol * min(128, pan) // 128
                    if vol_l != st.channel_vol:
                        st.channel_vol = vol_l
                        st.calculated_vol = (st.last_vol * st.channel_vol + 50) // 100
                        m.set_eff(E_M, st.calculated_vol & 0xFF)
                    if (event.note == 4 and chn < n_out_ch - 1
                            and chn_states[chn + 1].channel_vol != vol_r):
                        ns = chn_states[chn + 1]
                        ns.channel_vol = vol_r
                        cv = (st.last_vol * ns.channel_vol + 50) // 100
                        row_cells[chn + 1].set_eff(E_M, cv & 0xFF)
            elif cmd == SET_FROM_ADD:
                st.from_add = event.param
                st.sample_vib_speed = 0
                st.sample_vib_depth = 0
            elif cmd == FROM_ADD:
                st.from_add = (st.from_add + event.param) & 0xFF
            elif cmd == SAMPLE_VIB:
                st.sample_vib_speed = event.inst
                st.sample_vib_depth = event.param
            elif cmd in (FROM_AND_PITCH, REPLAY_FROM):
                if cmd == FROM_AND_PITCH:
                    st.last_note = note
                    m.instr = st.last_inst = mapped_inst
                if st.last_note >= NOTE_MIN:
                    m.note = st.last_note
                if note >= 0:
                    m.instr = st.last_inst = mapped_inst
                if cmd == REPLAY_FROM:
                    m.set_volbyte(193 + 1)           # vol-column tone porta g1
                if event.param or st.from_add or st.sample_vib_depth:
                    sample_vib = 0.0
                    if st.sample_vib_depth:
                        sample_vib = st.sample_vib_depth * (
                            np.sin(st.sample_vib_phase * (np.pi * 2.0 / 1024.0)
                                   + 1.5 * np.pi) - 1.0) / 4.0
                    pct = clamp(int(round(event.param + st.from_add + sample_vib)), 0, 255)
                    # OpenMPT: CMD_OFFSETPERCENTAGE = length*pct/256.
                    # Vanilla IT: Oxx = xx*256 frames, resolved per target sample.
                    _ti = m.instr if m.instr else st.last_inst
                    tgt = it_samples.get(inst_to_slot.get(_ti, _ti))
                    if tgt is not None and pct:
                        frames = len(tgt['data']) * pct // 256
                        oxx = min(255, (frames + 128) // 256)
                        if oxx > 0:
                            m.set_eff(E_O, oxx)
                st.tone_porta_remain = 0

            # Any event playing a note re-enables continuous effects
            if m.note != NOTE_NONE and m.note != NOTE_CUT:
                st.stopped = False
            elif st.stopped:
                continue

            if st.retrigger_remain:
                st.retrigger_remain = max(st.retrigger_remain, pattern_speed) - pattern_speed
                if m.eff == 0:
                    m.set_eff(E_Q, 0)

            # Fractional volume slides → channel volume slides (Nxy)
            if st.cur_vol_slide != 0:
                st.cur_vol_slide_amt += st.cur_vol_slide * pattern_speed
                if m.eff == 0:
                    amt = st.cur_vol_slide_amt
                    if pattern_speed > 1 and amt >= (pattern_speed - 1):
                        slide = min(15, int(amt / (pattern_speed - 1) + 0.5))
                        st.cur_vol_slide_amt -= slide * (pattern_speed - 1)
                        m.set_eff(E_N, slide << 4)
                    elif amt >= 1.0:
                        slide = min(15, int(amt + 0.5))
                        st.cur_vol_slide_amt -= slide
                        m.set_eff(E_N, (slide << 4) | 0x0F)
                    elif pattern_speed > 1 and amt <= -(pattern_speed - 1):
                        slide = min(15, int(-amt / (pattern_speed - 1) + 0.5))
                        st.cur_vol_slide_amt += slide * (pattern_speed - 1)
                        m.set_eff(E_N, slide)
                    elif amt <= -1.0:
                        slide = min(14, int(-amt + 0.5))
                        st.cur_vol_slide_amt += slide
                        m.set_eff(E_N, slide | 0xF0)

            # Fractional pitch slides → portamento (Fxx/Exx) or vol column
            if st.cur_pitch_slide != 0:
                st.cur_pitch_slide_amt += st.cur_pitch_slide * pattern_speed
                amt = st.cur_pitch_slide_amt
                if m.eff == 0:
                    if pattern_speed > 1 and amt >= (pattern_speed - 1):
                        slide = min(0xDF, int(amt / (pattern_speed - 1) + 0.5))
                        st.cur_pitch_slide_amt -= slide * (pattern_speed - 1)
                        m.set_eff(E_F, slide)
                    elif amt >= 1.0:
                        slide = min(15, int(amt + 0.5))
                        st.cur_pitch_slide_amt -= slide
                        m.set_eff(E_F, slide | 0xF0)
                    elif pattern_speed > 1 and amt <= -(pattern_speed - 1):
                        slide = min(0xDF, int(-amt / (pattern_speed - 1) + 0.5))
                        st.cur_pitch_slide_amt += slide * (pattern_speed - 1)
                        m.set_eff(E_E, slide)
                    elif amt <= -1.0:
                        slide = min(14, int(-amt + 0.5))
                        st.cur_pitch_slide_amt += slide
                        m.set_eff(E_E, slide | 0xF0)
                elif m.volcmd == 0:
                    if pattern_speed > 1 and amt / 4 >= (pattern_speed - 1):
                        slide = min(9, int(amt / (pattern_speed - 1) + 0.5) // 4)
                        st.cur_pitch_slide_amt -= slide * (pattern_speed - 1) * 4
                        m.set_volbyte(115 + slide)   # vol col porta up (f)
                    elif pattern_speed > 1 and amt / 4 <= -(pattern_speed - 1):
                        slide = min(9, int(-amt / (pattern_speed - 1) + 0.5) // 4)
                        st.cur_pitch_slide_amt += slide * (pattern_speed - 1) * 4
                        m.set_volbyte(105 + slide)   # vol col porta down (e)

            # Vibrato / tremolo (re-emit on free rows: emulates OpenMPT's
            # SONG_AUTO_VIBRATO/SONG_AUTO_TREMOLO persistence in vanilla IT)
            if m.eff == 0 and st.cur_vibrato and st.retrig_vibrato:
                m.set_eff(E_H, st.cur_vibrato)
                st.retrig_vibrato = False
            elif m.eff == 0 and st.cur_vibrato:
                m.set_eff(E_H, st.cur_vibrato)
            if m.eff == 0 and st.cur_tremolo and st.retrig_tremolo:
                m.set_eff(E_R, st.cur_tremolo)
                st.retrig_tremolo = False
            elif m.eff == 0 and st.cur_tremolo:
                m.set_eff(E_R, st.cur_tremolo)

            # Tone portamento continuation
            if m.eff != E_G and st.tone_porta_remain:
                if m.eff == 0:
                    m.set_eff(E_G, 0)
                elif m.volcmd == 0:
                    m.set_volbyte(193)               # vol col g0
                st.tone_porta_remain -= min(st.tone_porta_remain,
                                            st.tone_porta_amt * (pattern_speed - 1))

            st.sample_vib_phase = (st.sample_vib_phase
                                   + st.sample_vib_speed * pattern_speed) & 1023

            if (chn % 2 == 0 and st.last_inst
                    and st.last_inst <= len(instruments)
                    and (instruments[st.last_inst - 1].inst_flags & IF_SYNC_PLAY)):
                sync_play_command = Cell()
                sync_play_command.copy_from(m)
                apply_sync_play = True
                if (sync_play_command.instr
                        and instruments[st.last_inst - 1].channel == CH_STEREO_L):
                    sync_play_command.instr += 1


def _write_speed(pat, speed):
    """EffectWriter(CMD_SPEED).Row(0).RetryNextRow() port."""
    for row_cells in pat:
        for cell in row_cells:
            if cell.eff == 0:
                cell.set_eff(E_A, clamp(speed, 1, 255))
                return


# ──────────────────────────────────────────────────────────────────────────────
# IT writer (IT 2.14, samples-only, uncompressed)
# ──────────────────────────────────────────────────────────────────────────────

def _pack_pattern(pat, n_ch):
    out = bytearray()
    for row_cells in pat:
        for ch in range(min(n_ch, 64)):
            c = row_cells[ch]
            mask = 0
            note_byte = 0
            if c.note == NOTE_CUT:
                mask |= 1
                note_byte = 254
            elif c.note != NOTE_NONE:
                mask |= 1
                note_byte = clamp(c.note - 1, 0, 119)   # OpenMPT 1-based → IT byte
            if c.instr:
                mask |= 2
            if c.volcmd:
                mask |= 4
            if c.eff:
                mask |= 8
            if not mask:
                continue
            out.append((ch + 1) | 0x80)
            out.append(mask)
            if mask & 1:
                out.append(note_byte)
            if mask & 2:
                out.append(c.instr & 0xFF)
            if mask & 4:
                out.append(clamp(c.vol, 0, 212))
            if mask & 8:
                out.append(c.eff & 0xFF)
                out.append(c.par & 0xFF)
        out.append(0)
    return bytes(out)


def _write_it(path, title, order, it_samples, smp_num, patterns, n_ch,
              speed, tempo, num_channels, message):
    orders = [clamp(o, 0, 253) for o in order] + [255]
    ord_num = len(orders)
    pat_num = len(patterns)
    msg = bytes(message).replace(b'\r\n', b'\n').replace(b'\n', b'\r')[:7999] + b'\0' \
        if message else b''
    special = 0x01 if msg else 0x00

    header_size = 192 + ord_num + 4 * smp_num + 4 * pat_num
    pos = header_size
    msg_offset = 0
    if msg:
        msg_offset = pos
        pos += len(msg)

    # sample headers come next, then pattern data, then sample data
    smp_header_off = pos
    pos += 80 * smp_num
    pat_offsets = []
    packed_pats = []
    for pat in patterns:
        pk = _pack_pattern(pat, n_ch)
        packed_pats.append(pk)
        pat_offsets.append(pos)
        pos += 8 + len(pk)
    smp_data_offsets = {}
    for idx in sorted(it_samples):
        smp_data_offsets[idx] = pos
        pos += len(it_samples[idx]['data']) * 2

    buf = bytearray()
    buf += b'IMPM'
    buf += title.encode('latin-1', errors='replace')[:25].ljust(25, b'\0') + b'\0'
    buf += struct.pack('<BB', 4, 16)                 # PHiligt (rows/beat, rows/measure)
    buf += struct.pack('<HHHH', ord_num, 0, smp_num, pat_num)
    buf += struct.pack('<HH', 0x0214, 0x0214)        # Cwtv, Cmwt
    flags = 0x01 | 0x08                              # stereo + linear slides (no instruments)
    buf += struct.pack('<HH', flags, special)
    # GV, MV, IS, IT, Sep, PWD
    mv = clamp(512 // max(1, num_channels), 16, 128)  # OpenMPT m_nSamplePreAmp
    buf += struct.pack('<BBBBBB', 128, mv, clamp(speed, 1, 255), clamp(tempo, 32, 255), 128, 0)
    buf += struct.pack('<HI', len(msg), msg_offset)
    buf += b'\0' * 4
    # channel pan: Symphonie fixed hard L/R alternation (OpenMPT: (chn&1)?256:0)
    chnpan = bytearray()
    for i in range(64):
        if i < n_ch:
            chnpan.append(0 if (i % 2 == 0) else 64)
        else:
            chnpan.append(32 + 128)                  # unused channel: disabled
    buf += bytes(chnpan)
    buf += bytes([64] * 64)                          # channel volumes
    buf += bytes(orders)
    # no instrument offsets (InsNum=0)
    for idx in range(1, smp_num + 1):
        buf += struct.pack('<I', smp_header_off + 80 * (idx - 1))
    for off in pat_offsets:
        buf += struct.pack('<I', off)
    assert len(buf) == header_size, (len(buf), header_size)

    if msg:
        buf += msg

    # sample headers
    for idx in range(1, smp_num + 1):
        s = it_samples.get(idx)
        buf += b'IMPS'
        buf += b'\0' * 12                            # DOS filename
        buf += b'\0'                                 # reserved (0x00)
        if s is None:
            buf += struct.pack('<BBB', 64, 0, 64)    # GvL, Flg (no data), Vol
            buf += b'\0' * 26
            buf += struct.pack('<BB', 0x01, 0x20)    # Cvt signed, DfP center (off)
            buf += struct.pack('<IIII', 0, 0, 0, 8363)
            buf += struct.pack('<III', 0, 0, 0)
            buf += struct.pack('<BBBB', 0, 0, 0, 0)
            continue
        flg = 0x01 | 0x02                            # has data, 16-bit
        if s['loop']:
            flg |= 0x10
        buf += struct.pack('<BBB', s['gvl'], flg, 64)
        buf += s['name'].encode('latin-1', errors='replace')[:25].ljust(25, b'\0') + b'\0'
        buf += struct.pack('<BB', 0x01, 0x20)        # Cvt = signed PCM, DfP off
        buf += struct.pack('<IIII', len(s['data']),
                           s['loop_start'], s['loop_start'] + s['loop_len'],
                           clamp(s['c5speed'], 1, 9999999))
        buf += struct.pack('<III', 0, 0, smp_data_offsets[idx])
        buf += struct.pack('<BBBB', 0, 0, 0, 0)      # ViS, ViD, ViR, ViT

    # patterns
    for i, pk in enumerate(packed_pats):
        assert len(buf) == pat_offsets[i], (i, len(buf), pat_offsets[i])
        buf += struct.pack('<HH', len(pk), len(patterns[i]))
        buf += b'\0' * 4
        buf += pk

    # sample PCM (16-bit signed little-endian mono)
    for idx in sorted(it_samples):
        assert len(buf) == smp_data_offsets[idx]
        buf += it_samples[idx]['data'].astype('<i2').tobytes()

    with open(path, 'wb') as f:
        f.write(buf)


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    in_path = sys.argv[1]
    out_path = sys.argv[2] if len(sys.argv) > 2 else \
        os.path.splitext(in_path)[0] + '.it'
    convert(in_path, out_path)


if __name__ == '__main__':
    main()
