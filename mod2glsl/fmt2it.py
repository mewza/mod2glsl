#!/usr/bin/env python3
"""fmt2it.py: MED / OctaMED (MMD0 MMDC MMD1 MMD2 MMD3), STM and MTM modules -> IT for mod_player
(the role symmod2it.py has for SymMOD); 15-instrument Soundtracker and Mod's Grave modules -> a standard MOD (v2.1).

    python fmt2it.py SONG.med|SONG.stm|SONG.mtm [OUT.it]      (OUT: SONG without its extension + .it)
    python fmt2it.py SONG.m15|SONG.wow|SONG.mod [OUT.mod]     (OUT: SONG.mod, or SONG_m15.mod / SONG_wow.mod beside a .mod)

A port of the Surrealizer app's loaders (mikIT mod_loaders.h, libxmp's rules). The app's engine has
format rules mod_player's IT reader does not know; these become the nearest standard IT:
  STM  speed byte with a tempo factor -> Axx + Txx (Txx in a free channel of the row);
       every-tick volume slides scaled to the same amount per row
  MED  tempo in MED units -> Txx in BPM; 04 deep vibrato -> Hxy, depth x2; F1 / F3 / 1Fxy -> Qxy / SDx;
       instrument key maps (transpose, octave folding, multi-octave samples) baked into the notes;
       track volumes -> Mxx in the first pattern; every-tick slides (no STSLIDE) scaled to the same
       amount per row; instrument hold/decay -> a volume envelope (IT instrument mode; the app's
       hold-symbol rows that extend a hold are not carried); synth sequencing not carried
  MTM  MultiTracker's speed/tempo reset rule not carried
  all  volume 0 -> a note cut, or volume 1 when the track's volume comes back before its next note
       (mod_player's IT reader takes volume-column 1..64 only); the jump that loops the song -> B00
       (the app ends a song there; mod_player's NNA model ends only on a jump to order 0)
"""
import os
import struct
import sys

import numpy as np

NOTE_NONE = -1
NOTE_CUT = 254
MARK = b'F2IT'                     # IT header reserved field (0x3C): file written by fmt2it

MOD_C4 = (8363, 8413, 8463, 8529, 8581, 8651, 8723, 8757, 7895, 7941, 7985, 8046, 8107, 8169, 8232, 8280)


def _cstr(raw):
    return bytes(raw).split(b'\0')[0].decode('latin-1').rstrip()


def _clamp(v, lo, hi):
    return max(lo, min(hi, int(v)))


def _u16le(b, o):
    return struct.unpack_from('<H', b, o)[0]


def _u32le(b, o):
    return struct.unpack_from('<I', b, o)[0]


def _u16be(b, o):
    return struct.unpack_from('>H', b, o)[0]


def _u32be(b, o):
    return struct.unpack_from('>I', b, o)[0]


def _s8(v):
    return v - 256 if v > 127 else v


class Cell:
    __slots__ = ('note', 'ins', 'vol', 'eff', 'par')

    def __init__(self):
        self.note = NOTE_NONE      # 0..119 IT note, 254 cut
        self.ins = 0               # IT sample number (sample mode)
        self.vol = -1              # 0..64 volume column "set volume"
        self.eff = 0               # IT effect letter number (A = 1)
        self.par = 0

    def set(self, letter, par):
        self.eff = ord(letter) - 64
        self.par = int(par) & 0xFF


def _rows(n_rows, n_ch):
    return [[Cell() for _ in range(n_ch)] for _ in range(n_rows)]


def _sample(name='', data=None, vol=64, c5=8363, loop=False, ls=0, le=0, bidi=False, gvl=64):
    n = len(data) if data is not None else 0
    le = min(int(le), n)
    loop = bool(loop) and 0 <= ls < le
    return {'name': name, 'data': data if n else None, 'vol': _clamp(vol, 0, 64), 'gvl': _clamp(gvl, 0, 64),
            'c5': _clamp(c5 or 8363, 1, 9999999), 'loop': loop, 'bidi': loop and bool(bidi),
            'ls': int(ls) if loop else 0, 'le': le if loop else 0}


class Song:
    def __init__(self, fmt, title, n_ch):
        self.fmt = fmt
        self.title = title
        self.n_ch = n_ch
        self.flags = 0x01          # IT: 1 stereo, 16 old effects (Amiga slides)
        self.speed = 6
        self.tempo = 125
        self.gv = 128
        self.pan = [32] * 64
        self.chn_vol = [64] * 64
        self.orders = []
        self.patterns = []
        self.samples = []          # IT sample 1 = index 0
        self.envelopes = {}        # sample number -> volume envelope [(tick, 0..64)]: IT instrument mode
        self.notes = []            # printed with the summary


# ── ProTracker effect -> IT (the app's mod_eff_to_it) ──────────────────────────────────────────────

def put_pt(c, eff, par, hex_break=False):
    x = (par >> 4) & 0x0F
    y = par & 0x0F
    if eff == 0x0:
        if par:
            c.set('J', par)
    elif eff == 0x1:
        if par:
            c.set('F', min(par, 0xDF))
    elif eff == 0x2:
        if par:
            c.set('E', min(par, 0xDF))
    elif eff == 0x3:
        c.set('G', par)
    elif eff == 0x4:
        c.set('H', par)
    elif eff == 0x5:
        if par:
            c.set('L', x << 4 if x else y)
        else:
            c.set('G', 0)
    elif eff == 0x6:
        if par:
            c.set('K', x << 4 if x else y)
        else:
            c.set('H', 0)
    elif eff == 0x7:
        c.set('R', par)
    elif eff == 0x8:
        c.set('X', par)
    elif eff == 0x9:
        c.set('O', par)
    elif eff == 0xA:
        if par:
            c.set('D', x << 4 if x else y)          # PT: no memory, up wins
    elif eff == 0xB:
        c.set('B', par)
    elif eff == 0xC:
        c.vol = min(par, 64)
    elif eff == 0xD:
        c.set('C', min(63, par if hex_break else x * 10 + y))
    elif eff == 0xE:
        if x == 0x1:
            if y:
                c.set('F', 0xF0 | y)
        elif x == 0x2:
            if y:
                c.set('E', 0xF0 | y)
        elif x == 0x3:
            c.set('S', 0x10 | y)
        elif x == 0x4:
            c.set('S', 0x30 | (y & 7))
        elif x == 0x5:
            c.set('S', 0x20 | y)
        elif x == 0x6:
            c.set('S', 0xB0 | y)
        elif x == 0x7:
            c.set('S', 0x40 | (y & 7))
        elif x == 0x8:
            c.set('S', 0x80 | y)
        elif x == 0x9:
            if y:
                c.set('Q', y)
        elif x == 0xA:
            if y:
                c.set('D', (min(y, 14) << 4) | 0x0F)     # DFF reads as a fine slide down
        elif x == 0xB:
            if y:
                c.set('D', 0xF0 | y)
        elif x == 0xC:
            c.set('S', 0xC0 | y)
        elif x == 0xD:
            c.set('S', 0xD0 | y)
        elif x == 0xE:
            c.set('S', 0xE0 | y)
    elif eff == 0xF:
        if 0 < par < 0x20:
            c.set('A', par)
        elif par >= 0x20:
            c.set('T', par)


def _put_in_free_slot(row, letter, par):
    # one effect per IT cell: a second effect of the row goes to a channel with an empty effect slot
    for c in row:
        if not c.eff:
            c.set(letter, par)
            return True
    return False


# ── MTM (MultiTracker) ──────────────────────────────────────────────────────────────────────────────

def load_mtm(b):
    n = len(b)
    if n < 66 or b[:3] != b'MTM' or b[3] != 0x10:
        raise ValueError('not an MTM 1.0 module')
    ntrk = _u16le(b, 24)
    lastpat = b[26]
    lastord = b[27]
    cmtlen = _u16le(b, 28)
    nsmp = b[30]
    rows = b[32]
    nch = b[33]
    if rows != 64 or not 1 <= nch <= 32 or nsmp > 63:
        raise ValueError('MTM with %d rows, %d channels, %d samples not read' % (rows, nch, nsmp))
    s = Song('MTM', _cstr(b[4:24]), nch)
    o = 66
    if o + nsmp * 37 + 128 > n:
        raise ValueError('file ends inside the header')
    hdr = []
    for k in range(nsmp):
        z = o + k * 37
        length, ls, le = struct.unpack_from('<III', b, z + 22)
        hdr.append((_cstr(b[z:z + 22]), length, ls, le, b[z + 34], b[z + 35], b[z + 36] & 1))
    o += nsmp * 37
    s.orders = list(b[o:o + min(lastord + 1, 128)])
    o += 128
    otrk = o
    o += ntrk * 192
    opat = o
    if opat + (lastpat + 1) * 64 > n:
        raise ValueError('file ends inside the pattern table')
    kinds = set()
    same_row = False
    for t in range(ntrk):
        for r in range(64):
            q = otrk + t * 192 + r * 3
            if q + 2 < n and b[q + 1] & 15 == 0xF:
                kinds.add(b[q + 2] >= 0x20)
    for p in range(lastpat + 1):
        pat = _rows(64, nch)
        row_f = [0] * 64
        for ch in range(nch):
            trk = _u16le(b, opat + p * 64 + ch * 2)
            if not trk or trk > ntrk or otrk + trk * 192 > n:
                continue
            t = otrk + (trk - 1) * 192
            for r in range(64):
                a, bb, par = b[t + r * 3], b[t + r * 3 + 1], b[t + r * 3 + 2]
                c = pat[r][ch]
                note = a >> 2
                ins = ((a & 3) << 4) | (bb >> 4)
                eff = bb & 15
                if note:
                    c.note = min(119, note + 36)
                if ins:
                    c.ins = ins
                if eff == 0xE and par >> 4 == 0x8:
                    c.set('X', (par & 15) * 17)
                else:
                    put_pt(c, eff, par, hex_break=True)
                if eff == 0xF:
                    row_f[r] |= 2 if par >= 0x20 else 1
        same_row = same_row or 3 in row_f
        s.patterns.append(pat)
    if any(p >= len(s.patterns) for p in s.orders):
        s.patterns.append(_rows(64, nch))           # orders past the last pattern: an empty one
        s.orders = [min(p, len(s.patterns) - 1) for p in s.orders]
    if len(kinds) == 2 and not same_row:
        s.notes.append("MultiTracker's speed/tempo reset rule (the app's engine) not carried")
    o = opat + (lastpat + 1) * 64 + cmtlen
    for name, length, ls, le, ft, vol, is16 in hdr:
        loop = le > 2
        raw = b[o:o + length] if o < n else b''
        o += length
        if is16:
            u = np.frombuffer(raw[:len(raw) // 2 * 2], dtype='<u2').astype(np.int32)
            data = (u - 32768).astype(np.int16)
            ls //= 2
            le //= 2
        else:
            data = (np.frombuffer(raw, dtype=np.uint8).astype(np.int16) - 128).astype(np.int8)
        s.samples.append(_sample(name, data, min(64, vol), MOD_C4[ft & 15], loop, ls, le))
    s.pan = [((b[34 + ch] & 15) << 2) + 2 for ch in range(32)] + [32] * 32
    return s


# ── STM (Scream Tracker 2) ──────────────────────────────────────────────────────────────────────────

def stm_test(b):
    if len(b) < 64 or b[28] not in (0x1A, 0x02) or b[29] > 2:
        return False
    if 100 * b[30] + b[31] not in (110, 200, 210, 220, 221):
        return False
    if any(v and (v < 32 or v > 126) for v in b[20:28]):
        return False
    return b[60:64] != b'SCRM'


def stm_bpm(spd, factor):
    sf = (140, 50, 25, 15, 10, 7, 6, 4, 3, 3, 2, 2, 2, 2, 1, 1)
    div = 50 - ((sf[spd & 15] * factor) >> 4)
    tf = int(23863 / div) if div else -1             # C division
    tf &= 0xFFFF
    return (23863 * 5 + tf) // (tf * 2) if tf else 125


def stm_tempo(t, v221):
    if v221:
        spd = t >> 4
        bpm = stm_bpm(spd, t & 15)
    else:
        spd = t // 10
        bpm = stm_bpm(min(spd, 15), t % 10)
    return max(spd, 1), max(bpm, 20)


def load_stm(b):
    n = len(b)
    if not stm_test(b) or b[29] != 2:
        raise ValueError('not an STM module (songs with external samples are not read)')
    ver = 100 * b[30] + b[31]
    nins = 31
    nord = 128
    tempo = 0x60
    o = 48
    if ver >= 200:
        tempo = b[32]
        npat = b[33]
        nord = 64 if ver == 200 else 128
    else:
        if _u16le(b, 32) > 32 or b[41] != 4 or _u16le(b, 42) != 64:
            raise ValueError('STM 1.10 header not read')
        nins = _u16le(b, 32)
        nord = min(256, _u16le(b, 34))
        npat = _u16le(b, 36)
        tempo = b[40]
        o = 48 + _u16le(b, 46)
    v221 = ver >= 221
    s = Song('STM', _cstr(b[0:20]), 4)
    s.speed, bpm = stm_tempo(tempo, v221)
    s.tempo = min(255, bpm)
    if o + nins * 32 + nord > n:
        raise ValueError('file ends inside the header')
    for k in range(nins):
        z = o + k * 32
        spos = _u16le(b, z + 14) << 4
        length = _u16le(b, z + 16)
        ls = _u16le(b, z + 18)
        le = _u16le(b, z + 20)
        vol = b[z + 22]
        c5 = _u16le(b, z + 24) or 8363
        if not vol or not length or not spos or spos >= n:
            length = 0
        else:
            length = min(length, n - spos)
        if le == 0xFFFF:
            le = 0
        le = min(le, length)
        data = np.frombuffer(b[spos:spos + length], dtype=np.int8).copy()
        s.samples.append(_sample(_cstr(b[z:z + 12]), data, min(64, vol), c5, le > 0 and ls + 1 < le, ls, le))
    o += nins * 32
    blank = False
    for k in range(nord):
        p = b[o + k]
        if p >= 99:
            break
        if p >= npat:
            blank = True
        s.orders.append(min(p, npat))
    o += nord
    speeds = 0
    for p in range(npat + (1 if blank else 0)):
        pat = _rows(64, 4)
        if p < npat:
            for r in range(64):
                for ch in range(4):
                    if o + 4 > n:
                        break
                    c = pat[r][ch]
                    b0 = b[o]
                    if b0 in (251, 252):                    # one-byte empty cell
                        o += 1
                        continue
                    if b0 in (253, 254):
                        c.note = NOTE_CUT
                    elif b0 < 251:
                        c.note = min(119, 36 + 12 * (b0 >> 4) + (b0 & 15))
                    if b0 == 253:                           # one-byte note cut
                        o += 1
                        continue
                    ins = b[o + 1] >> 3
                    vol = (b[o + 1] & 7) + ((b[o + 2] & 0xF0) >> 1)
                    if ins:
                        c.ins = ins
                    if ver >= 200:
                        if vol <= 64:
                            c.vol = vol
                    elif vol > 0:
                        c.vol = 0 if vol > 64 else vol
                    e = b[o + 2] & 15
                    par = b[o + 3]
                    if e == 1:
                        if par:
                            c.set('A', 0)                   # filled below with the speed
                            c.par = 0x100 | par             # marker: ST2 speed byte
                            speeds += 1
                    elif e == 3:
                        c.set('C', 0)                       # ST2 always breaks to row 0
                    elif 2 <= e <= 10:
                        c.eff = e
                        c.par = par
                    o += 4
        s.patterns.append(pat)
    lost = 0
    for pat in s.patterns:
        for row in pat:
            for c in row:
                if c.eff == 1 and c.par & 0x100:
                    spd, bpm = stm_tempo(c.par & 0xFF, v221)
                    c.set('A', min(spd, 31))
                    if not _put_in_free_slot(row, 'T', _clamp(bpm, 32, 255)):
                        lost += 1
    if lost:
        s.notes.append('%d of %d ST2 tempo changes had no free effect slot for Txx' % (lost, speeds))
    n_scaled = scale_slides(s, pitch=False)
    if n_scaled:
        s.notes.append('%d volume slides scaled: ST2 slides on every tick, IT from tick 1' % n_scaled)
    s.flags = 0x10 | 0x01
    s.gv = min(128, (b[34] if ver >= 200 else 64) * 2)
    s.pan = [13, 51, 51, 13] + [32] * 60
    return s


# ── MED / OctaMED (MMD0 MMDC MMD1 MMD2 MMD3) ────────────────────────────────────────────────────────

_MED_COMPAT = (195, 97, 65, 49, 39, 32, 28, 24, 22, 20)
_MED_8CH = (179, 164, 152, 141, 131, 123, 116, 110, 104, 99)
_OCT_N = (5, 3, 2, 4, 6, 7)
_OCT_INS = ((1, 1, 1, 0, 0, 0, 0, 0, 0), (2, 2, 2, 2, 2, 2, 1, 1, 0), (3, 3, 3, 2, 2, 2, 1, 1, 0),
            (4, 4, 4, 3, 2, 2, 1, 1, 0), (5, 5, 5, 5, 4, 3, 2, 1, 0), (6, 6, 6, 6, 5, 4, 3, 2, 1))
_OCT_XPO = ((12, 12, 12, 0, 0, 0, 0, 0, 0), (12, 12, 12, 12, 12, 12, 0, 0, -12), (12, 12, 12, 0, 0, 0, -12, -12, -24),
            (24, 24, 24, 12, 0, 0, -12, -24, -36), (12, 12, 12, 12, 0, -12, -24, -36, -48),
            (12, 12, 12, 12, 0, -12, -24, -36, -48))


def med_tempo(t, bpm, ch8):
    if t > 0:
        if ch8:
            return _MED_8CH[min(t, 10) - 1]
        if t <= 10 and not bpm:
            return _MED_COMPAT[t - 1]
    return t


def load_med(b):
    n = len(b)
    if n < 52 or b[:3] != b'MMD' or b[3] not in b'0123C':
        raise ValueError('not a MED module (MMD0 MMDC MMD1 MMD2 MMD3)')
    mmdc = b[3] == ord('C')
    ver = 0 if mmdc else b[3] - 0x30

    def inside(o, k):
        return o and o + k <= n

    o_song = _u32be(b, 8)
    o_blk = _u32be(b, 16)
    o_smp = _u32be(b, 24)
    o_exp = _u32be(b, 32)
    if not inside(o_song, 788) or not o_blk:
        raise ValueError('MED song header out of the file')
    sg = o_song
    nblk = _u16be(b, sg + 504)
    slen = _u16be(b, sg + 506)
    deftempo = _u16be(b, sg + 764)
    transp = _s8(b[sg + 766])
    flags = b[sg + 767]
    flags2 = b[sg + 768]
    tempo2 = b[sg + 769]
    nins = b[sg + 787]
    if nins > 63 or nblk > 4096 or (ver < 2 and (nblk > 255 or slen > 256)):
        raise ValueError('MED header out of range')
    hexvol = bool(flags & 0x10)
    stslide = bool(flags & 0x20)
    ch8 = bool(flags & 0x40)
    bpm = bool(flags2 & 0x20)
    bpmlen = 1 + (flags2 & 0x1F)

    o_es = o_ii = 0
    es_n = es_z = ii_n = ii_z = 0
    sn_len = 0
    title = ''
    if inside(o_exp, 52):
        o_es = _u32be(b, o_exp + 4)
        es_n = _u16be(b, o_exp + 8)
        es_z = _u16be(b, o_exp + 10)
        o_ii = _u32be(b, o_exp + 20)
        ii_n = _u16be(b, o_exp + 24)
        ii_z = _u16be(b, o_exp + 26)
        o_sn = _u32be(b, o_exp + 44)
        sn_len = _u32be(b, o_exp + 48)
        if inside(o_sn, min(sn_len, 64)):
            title = _cstr(b[o_sn:o_sn + min(sn_len, 64)])
    if es_z > 18:                                       # libxmp mmd_tracker_version
        medver = 0x7000
    elif ver >= 3 or es_z > 10:
        medver = 0x6000
    elif es_z > 8:
        medver = 0x5002
    elif es_z > 4 or ver >= 2:
        medver = 0x5000
    elif sn_len > 0 or ver >= 1:
        medver = 0x3000
    elif es_z > 2:
        medver = 0x2000 if ch8 else 0x0320
    elif o_exp:
        medver = 0x1000 if ch8 else 0x0300
    else:
        medver = 0x0210
    med3 = medver >= 0x3000                             # OctaMED 3.00+: a hold symbol sets the default volume

    # play sequence
    seq = []
    if ver < 2:
        seq = list(b[sg + 508:sg + 508 + slen])
    else:
        o_pst = _u32be(b, sg + 508)
        o_sec = _u32be(b, sg + 512)
        npseq = _u16be(b, sg + 522)

        def playseq(k):
            if k < 0 or k >= npseq or not inside(o_pst + 4 * k, 4):
                return
            ps = _u32be(b, o_pst + 4 * k)
            if not inside(ps, 42):
                return
            for i in range(_u16be(b, ps + 40)):
                if not inside(ps + 42 + 2 * i, 2):
                    break
                v = _u16be(b, ps + 42 + 2 * i)
                if v < 0x8000:
                    seq.append(v)
                elif v == 0x8002:                       # STOP
                    break

        if inside(o_sec, 2 * slen):
            for k in range(slen):
                playseq(_u16be(b, o_sec + 2 * k))
        else:
            playseq(0)

    # blocks
    csz = 4 if ver >= 1 else 3
    blks = []
    nch = 0
    for k in range(nblk):
        if not inside(o_blk + 4 * k, 4):
            raise ValueError('MED block table out of the file')
        o = _u32be(b, o_blk + 4 * k)
        tracks = lines = 0
        cells = b''
        if o:
            q = None
            if ver >= 1 and inside(o, 8):
                tracks = _u16be(b, o)
                lines = _u16be(b, o + 2) + 1
                q = o + 8
            elif ver == 0 and inside(o, 2):
                tracks = b[o]
                lines = b[o + 1] + 1
                q = o + 2
            if q is not None:
                if tracks > 64 or lines > 9999:
                    raise ValueError('MED block %d: %d tracks, %d lines' % (k, tracks, lines))
                sz = tracks * lines * csz
                if mmdc:                                # runs of zeros + literal bytes
                    buf = bytearray(sz)
                    j = 0
                    while j < sz and q < n:
                        pk = b[q]
                        q += 1
                        if pk & 0x80:
                            j += 256 - pk
                            continue
                        for _ in range(pk + 1):
                            if j >= sz or q >= n:
                                break
                            buf[j] = b[q]
                            j += 1
                            q += 1
                    cells = bytes(buf)
                else:
                    cells = b[q:q + sz].ljust(sz, b'\0')
                nch = max(nch, tracks)
        blks.append((tracks, lines, cells))
    if nch < 1:
        raise ValueError('MED song without tracks')

    # instruments -> samples + key maps (note, sample) per IT key
    ie = [dict(hold=0, decay=0, ft=0, dpitch=0, iflags=0, lrep=0, llen=0) for _ in range(nins)]
    if es_z > 0 and inside(o_es, es_n * es_z):
        for i in range(min(nins, es_n)):
            e = o_es + i * es_z
            x = ie[i]
            if es_z >= 2:
                x['hold'] = b[e]
                x['decay'] = b[e + 1]
            if es_z >= 4:
                x['ft'] = _s8(b[e + 3])
            if es_z >= 8:
                x['dpitch'] = b[e + 4]
                x['iflags'] = b[e + 5]
            if es_z >= 18:
                x['lrep'] = _u32be(b, e + 10)
                x['llen'] = _u32be(b, e + 14)
    s = Song('OctaMED MMD%d' % ver if ver >= 2 else ('MED MMDC' if mmdc else 'MED MMD%d' % ver), title, min(nch, 64))
    keymaps = []
    for i in range(nins):
        x = ie[i]
        name = ''
        if i < ii_n and ii_z >= 40 and inside(o_ii + i * ii_z, 40):
            name = _cstr(b[o_ii + i * ii_z:o_ii + i * ii_z + 40])
        ss = sg + 8 * i
        rep = _u16be(b, ss)
        replen = _u16be(b, ss + 2)
        svol = min(64, b[ss + 6])
        strans = _s8(b[ss + 7])
        o = _u32be(b, o_smp + 4 * i) if o_smp and inside(o_smp + 4 * i, 4) else 0
        if not o_smp or not inside(o, 6):
            keymaps.append(None)
            continue
        ilen = _u32be(b, o)
        typ = struct.unpack_from('>h', b, o + 4)[0]
        stype = typ & ~0x38
        loop = replen > 1
        bidi = False
        enable = True
        if ver >= 2 and es_z >= 8:
            loop = bool(x['iflags'] & 1)
            bidi = bool(x['iflags'] & 8)
            enable = not x['iflags'] & 4
        strn = 36 + strans
        lrep = rep << 1
        llen = replen << 1
        if ver >= 3 and es_z >= 18:
            lrep = x['lrep']
            llen = x['llen']
        dpitch = x['dpitch'] - 1 if x['dpitch'] else 53     # MMD3 default-pitch event (note 0x01)
        c5 = MOD_C4[x['ft'] & 15]
        base = len(s.samples) + 1
        km = None

        def pcm8(at, length):
            length = min(length, n - at if at < n else 0)
            return np.frombuffer(b[at:at + length], dtype=np.int8).copy()

        def key_all(tr):
            return [(_clamp(k + tr + (dpitch if ver >= 3 and k == 12 else 0), 0, 119), base) for k in range(120)]

        if typ in (-1, -2):                                 # synth / hybrid
            if not inside(o, 278):
                keymaps.append(None)
                continue
            vtl = _u16be(b, o + 14)
            wtl = _u16be(b, o + 16)
            wforms = _u16be(b, o + 20)
            if wforms == 0xFFFF or not 1 <= wforms <= 64 or vtl > 128 or wtl > 128 or not inside(o + 278, 4 * wforms):
                keymaps.append(None)
                continue
            if typ == -2:
                h = o + _u32be(b, o + 278)
                if not inside(h, 6) or _u16be(b, h + 4) != 0:
                    keymaps.append(None)
                    continue
                if ver >= 3:
                    strn -= 24
                s.samples.append(_sample(name, pcm8(h + 6, _u32be(b, h)), svol if enable else 0, 8363,
                                         loop, lrep, lrep + llen, bidi))
                km = key_all(strn)
            else:
                w = b[o + 150] if wtl > 0 and b[o + 150] < wforms else 0
                h = o + _u32be(b, o + 278 + 4 * w)
                if not inside(h, 2):
                    keymaps.append(None)
                    continue
                data = pcm8(h + 2, _u16be(b, h) * 2)
                gvl = b[o + 22] if vtl > 0 and b[o + 22] <= 64 else 64
                s.samples.append(_sample(name, data, 64 if enable else 0, 8363, True, 0, len(data), gvl=gvl))
                km = key_all(12 + strans)
        elif 1 <= typ <= 6:                                 # IFFOCT: octaves, smallest first
            no = _OCT_N[typ - 1]
            size = ilen // ((1 << no) - 1)
            at = o + 6
            for j in range(no):
                s.samples.append(_sample(name, pcm8(at, size << j), svol if enable else 0, c5,
                                         loop, lrep << j, (lrep + llen) << j, bidi))
                at += size << j
            km = []
            for k in range(120):
                j = k // 12
                sub = _OCT_INS[no - 2][j] if j < 9 else 0
                xpo = _OCT_XPO[no - 2][j] if j < 9 else 0
                km.append((_clamp(k + strn - 24 + xpo, 0, 119), base + sub))
        elif stype in (0, 7):                               # sample (16-bit / stereo)
            if (ver >= 3 and stype == 0) or stype == 7:
                strn -= 24
            is16 = bool(typ & 0x10)
            st = bool(typ & 0x20)
            fr = ilen >> 1 if is16 else ilen
            at = o + 6
            bps = 2 if is16 else 1
            avail = (n - at) // bps if at < n else 0
            length = min(fr, avail // 2 if st else avail)
            if is16:
                d = np.frombuffer(b[at:at + 2 * length], dtype='>i2').astype(np.int32)
                if st:
                    d = (d + np.frombuffer(b[at + 2 * fr:at + 2 * fr + 2 * length], dtype='>i2').astype(np.int32)) // 2
                data = d.astype(np.int16)
            else:
                d = np.frombuffer(b[at:at + length], dtype=np.int8).astype(np.int32)
                if st:
                    d = (d + np.frombuffer(b[at + fr:at + fr + length], dtype=np.int8).astype(np.int32)) // 2
                data = d.astype(np.int8)
            s.samples.append(_sample(name, data, svol if enable else 0, c5, loop, lrep, lrep + llen, bidi))
            octs = 5 if stype == 7 else 3
            km = []
            for k in range(120):
                j = k // 12
                if ver >= 3:
                    xpo = dpitch if k == 12 else 0
                else:
                    xpo = 12 * (1 - j) if j < 1 else (-12 * (j - octs) if j > octs else 0)
                km.append((_clamp(k + strn + xpo, 0, 119), base))
        keymaps.append(km)
    if not s.samples:
        raise ValueError('MED song without samples')
    # hold / decay: full volume for `hold` ticks, then `decay` volume steps per tick (0: cut)
    held = 0
    for i, km in enumerate(keymaps):
        hold = ie[i]['hold']
        decay = ie[i]['decay']
        if not hold or km is None:
            continue
        pts = [(0, 64)]
        if hold > 1:
            pts.append((hold - 1, 64))
        if decay:
            pts.append((hold - 1 + max(1, _round(64 / decay)), 0))
        else:
            pts.append((hold, 0))
        for smp in {smp for _, smp in km}:
            s.envelopes[smp] = pts
        held += 1
    if held:
        s.notes.append('%d instruments: hold/decay -> volume envelope (IT instrument mode)' % held)
    if len(s.samples) > 63:
        s.notes.append('%d samples: mod_player addresses 63' % len(s.samples))

    def to_bpm(t):
        v = med_tempo(t, bpm, ch8)
        if ch8:
            return v
        if bpm:
            return v * bpmlen / 4
        return v * 125 / 33

    def fx(cmd, par, has_note, c):
        if cmd in (0x00, 0x03, 0x05, 0x06, 0x07, 0x0B):
            put_pt(c, cmd, par)
        elif cmd in (0x01, 0x02):
            if par:
                put_pt(c, cmd, par)
        elif cmd == 0x04:
            c.set('H', (par & 0xF0) | min(15, (par & 15) * 2))     # MED vibrato: twice ProTracker's depth
        elif cmd == 0x09:
            if 1 <= par <= 0x20:
                c.set('A', min(par, 31))
        elif cmd in (0x0A, 0x0D):
            put_pt(c, 0xA, par)
        elif cmd == 0x0C:
            c.vol = min(64, par if hexvol else (par >> 4) * 10 + (par & 15))
        elif cmd == 0x0F:
            if par == 0:
                c.set('C', 0)
            elif par <= 0xF0:
                c.set('T', _clamp(round(to_bpm(par)), 32, 255))
            elif par == 0xF1:
                c.set('Q', 3)                       # play twice
            elif par == 0xF2:
                c.set('S', 0xD3)                    # delay
            elif par == 0xF3:
                c.set('Q', 2)                       # play three times
            elif par == 0xFF:
                c.note = NOTE_CUT
        elif cmd == 0x11:
            if par:
                c.set('F', 0xF0 | min(par, 15))
        elif cmd == 0x12:
            if par:
                c.set('E', 0xF0 | min(par, 15))
        elif cmd == 0x14:
            put_pt(c, 0x4, par)
        elif cmd == 0x16:
            c.set('S', 0xB0 | min(par, 15))
        elif cmd == 0x18:
            c.set('S', 0xC0 | min(par, 15))
        elif cmd == 0x19:
            c.set('O', par)
        elif cmd == 0x1A:
            if par:
                c.set('D', (min(par, 14) << 4) | 0x0F)
        elif cmd == 0x1B:
            if par:
                c.set('D', 0xF0 | min(par, 15))
        elif cmd == 0x1D:
            c.set('C', par)
        elif cmd == 0x1E:
            c.set('S', 0xE0 | min(par, 15))
        elif cmd == 0x1F:
            if par and has_note:
                if par >> 4:
                    c.set('S', 0xD0 | (par >> 4))   # delay
                else:
                    c.set('Q', par & 15)            # retrigger
        elif cmd == 0x2E:
            if par >= 0xF0 or par <= 0x10:
                c.set('X', min(255, (_s8(par) + 16) << 3))

    # patterns: blocks (> 256 lines split), notes through the key maps
    nc = s.n_ch
    last_ins = [0] * nc
    cur_smp = [0] * nc
    blk_pat = [0] * nblk
    blk_cnt = [0] * nblk
    pats = {}
    order_blocks = [k for k in seq if 0 <= k < nblk]

    def convert(k):
        tracks, lines, cells = blks[k]
        lines = lines or 64
        parts = []
        for part in range((lines + 255) // 256):
            r0 = part * 256
            rows = _rows(min(256, lines - r0), nc)
            for r in range(len(rows) if tracks else 0):
                for t in range(min(tracks, nc)):
                    q = ((r0 + r) * tracks + t) * csz
                    p = cells[q:q + csz]
                    if csz == 4:
                        note, ins, cmd, par = p[0] & 0x7F, p[1] & 0x3F, p[2], p[3]
                    else:
                        note = p[0] & 0x3F
                        ins = (p[1] >> 4) | ((p[0] & 0x80) >> 3) | ((p[0] & 0x40) >> 1)
                        cmd = p[1] & 15
                        par = p[2]
                    c = rows[r][t]
                    key = note + 11 + transp if note else -1
                    has_note = 0 <= key <= 119
                    if ins and has_note:
                        last_ins[t] = ins
                    inst = last_ins[t]
                    km = keymaps[inst - 1] if 0 < inst <= len(keymaps) else None
                    if has_note:
                        if km is None:
                            c.note = NOTE_CUT               # empty instrument: silence
                        else:
                            nt, smp = km[key]
                            c.note = nt
                            if ins or smp != cur_smp[t] or smp in s.envelopes:
                                c.ins = smp             # an envelope restarts on notes with an instrument
                            cur_smp[t] = smp
                    elif ins and med3:
                        # hold symbol (instrument, no note): the note plays on at the instrument's default volume
                        ikm = keymaps[ins - 1] if ins <= len(keymaps) else None
                        if ikm is not None:
                            c.vol = s.samples[ikm[60][1] - 1]['vol']
                    fx(cmd, par, has_note, c)
            parts.append(rows)
        return parts

    for k in list(dict.fromkeys(order_blocks)) + list(range(nblk)):
        if k not in pats:
            pats[k] = convert(k)                    # song order first: last instrument per track carries
    for k in range(nblk):
        blk_pat[k] = len(s.patterns)
        blk_cnt[k] = len(pats[k])
        s.patterns.extend(pats[k])
    for k in order_blocks:
        for part in range(blk_cnt[k]):
            if len(s.orders) < 255:
                s.orders.append(min(199, blk_pat[k] + part))
    if len(s.patterns) > 200:
        raise ValueError('MED song with %d patterns (IT: 200)' % len(s.patterns))

    # channels: pans, track volumes (mod_player reads Mxx, not the IT header's channel volumes)
    if ver < 2:
        lrrl = (16, 48, 48, 16)
        s.pan = [lrrl[c & 3] for c in range(64)]
        s.chn_vol = [min(64, b[sg + 770 + c]) if c < 16 else 64 for c in range(64)]
    else:
        o_tv = _u32be(b, sg + 516)
        o_tp = _u32be(b, sg + 524)
        s.chn_vol = [min(64, b[o_tv + c]) if c < nc and inside(o_tv + c, 1) else 64 for c in range(64)]
        s.pan = [_clamp(32 + 2 * _s8(b[o_tp + c]), 0, 64) if c < nc and inside(o_tp + c, 1) else 32 for c in range(64)]
    first = s.patterns[s.orders[0]] if s.orders else None
    for c in range(nc):
        if s.chn_vol[c] >= 64 or first is None:
            continue
        free = next((r for r, row in enumerate(first) if not row[c].eff), None)
        if free is None:
            s.notes.append('track %d volume %d: no free effect slot in the first pattern' % (c + 1, s.chn_vol[c]))
            continue
        first[free][c].set('M', s.chn_vol[c])       # first free row; the track's earlier notes play at 64
        if any(first[r][c].note != NOTE_NONE for r in range(free)):
            s.notes.append('track %d volume %d: Mxx on row %d, after its first note' % (c + 1, s.chn_vol[c], free))
    s.flags = 0x01
    s.speed = _clamp(tempo2 or 6, 1, 31)
    s.tempo = _clamp(round(to_bpm(deftempo)), 32, 255) if deftempo else 125
    if not stslide:
        n_scaled = scale_slides(s)
        s.notes = [t for t in s.notes if not t.startswith('MED slides')]
        if n_scaled:
            s.notes.append('%d slides scaled: MED slides on every tick, IT from tick 1' % n_scaled)
    return s


# ── engine rules mod_player has no form for ─────────────────────────────────────────────────────────

def _round(v):
    return int(v + 0.5)


def _scale_cell(c, speed, pitch):
    # one row of an every-tick slide (ticks 0..speed-1) as an IT slide (ticks 1..speed-1)
    if not c.eff or not c.par:
        return False
    letter = chr(c.eff + 64)
    x = c.par >> 4
    y = c.par & 15
    f = speed / (speed - 1) if speed > 1 else 0
    if letter in 'DKL':
        if x and y:
            return False                            # fine slide (tick 0 only on both sides), or no slide
        if speed == 1:
            if letter != 'D':
                return False
            c.par = (min(x, 14) << 4) | 0x0F if x else 0xF0 | y      # the whole row on tick 0
            return True
        if x:
            c.par = min(15, _round(x * f)) << 4
        else:
            c.par = min(15, _round(y * f))
        return True
    if not pitch:
        return False
    if letter in 'EF':
        if c.par >= 0xE0:
            return False                            # fine / extra fine
        if speed == 1:
            c.par = 0xF0 | min(15, c.par)
        else:
            c.par = min(0xDF, _round(c.par * f))
        return True
    if letter == 'G' and speed > 1:
        c.par = min(255, _round(c.par * f))
        return True
    return False


def scale_slides(s, pitch=True):
    # MED without STSLIDE (all slides), STM (volume slides): speed followed in song order,
    # each pattern scaled at its first play
    seen = set()
    speed = s.speed
    n = 0
    for p in s.orders:
        if p >= len(s.patterns):
            continue
        first = p not in seen
        seen.add(p)
        for row in s.patterns[p]:
            for c in row:
                if c.eff == 1 and c.par:
                    speed = min(c.par, 31)
            if first:
                n += sum(1 for c in row if _scale_cell(c, speed, pitch))
    return n


def _revives(c):
    # an event that brings a silent note back before the next note
    if c.ins or c.vol > 0:
        return True
    if not c.eff or not c.par:
        return False
    letter = chr(c.eff + 64)
    x = c.par >> 4
    y = c.par & 15
    if letter in 'DKL':
        return x > 0 and (y == 0 or y == 15)
    return letter in 'RM'


def fix_volume_zero(s):
    # mod_player's IT reader takes volume-column 1..64 only: volume 0 becomes a note cut when nothing
    # raises the volume before the track's next note, else volume 1 (-36 dB)
    cuts = ones = 0
    for pat in s.patterns:
        for ch in range(s.n_ch):
            for r, row in enumerate(pat):
                c = row[ch]
                if c.vol != 0:
                    continue
                back = bool(c.eff) and _revives(_eff_only(c))          # the cell's own effect
                if not back:
                    for row2 in pat[r + 1:]:
                        c2 = row2[ch]
                        if c2.note != NOTE_NONE:
                            break
                        if _revives(c2):
                            back = True
                            break
                if back:
                    c.vol = 1
                    ones += 1
                else:
                    c.vol = -1
                    c.note = NOTE_CUT
                    cuts += 1
    if cuts or ones:
        s.notes.append('volume 0 (mod_player reads 1..64): %d note cuts, %d at volume 1' % (cuts, ones))


def _eff_only(c):
    e = Cell()
    e.eff = c.eff
    e.par = c.par
    return e


def end_song_loops(s):
    # the app ends a song where a jump revisits an order; mod_player's NNA model ends only on a jump
    # to order 0 (else it runs 30 minutes): the jump back becomes B00
    n = len(s.orders)
    visited = set()
    pos = 0
    start = 0
    while 0 <= pos < n and pos not in visited:
        visited.add(pos)
        p = s.orders[pos]
        pat = s.patterns[p] if p < len(s.patterns) else []
        nxt = pos + 1
        nrow = 0
        for r in range(min(start, len(pat)), len(pat)):
            jump = None
            brk = None
            for c in pat[r]:
                if c.eff == 2:
                    jump = c
                elif c.eff == 3:
                    brk = c.par
            if jump is None and brk is None:
                continue
            if jump is not None:
                if jump.par in visited and jump.par != 0:
                    s.notes.append('song loop: jump to order %d -> B00 (the song ends there)' % jump.par)
                    jump.par = 0
                    return
                nxt = jump.par
            nrow = brk if brk is not None else 0
            break
        pos = nxt
        start = nrow


# ── IT writer (sample mode; instruments only to carry envelopes) ─────────────────────────────────────────────────────────────────────────

def _fixed(text, n):
    return text.encode('latin-1', errors='replace')[:n - 1].ljust(n, b'\0')


def _pack(rows, n_ch):
    out = bytearray()
    for row in rows:
        for ch in range(n_ch):
            c = row[ch]
            mask = 0
            if c.note != NOTE_NONE:
                mask |= 1
            if c.ins:
                mask |= 2
            if c.vol >= 0:
                mask |= 4
            if c.eff:
                mask |= 8
            if not mask:
                continue
            out.append((ch + 1) | 0x80)
            out.append(mask)
            if mask & 1:
                out.append(c.note)
            if mask & 2:
                out.append(c.ins & 0xFF)
            if mask & 4:
                out.append(c.vol)
            if mask & 8:
                out.append(c.eff)
                out.append(c.par & 0xFF)
        out.append(0)
    return bytes(out)


def _sample_bytes(sm):
    d = sm['data']
    if d is None:
        return b''
    if d.dtype == np.int16:
        return d.astype('<i2').tobytes()
    return d.astype(np.int8).tobytes()


def _env(points):
    pts = list(points or [])[:25]
    out = bytearray([1 if pts else 0, len(pts), 0, 0, 0, 0])
    for i in range(25):
        tick, value = pts[i] if i < len(pts) else (0, 0)
        out += bytes([_clamp(value, 0, 64)]) + struct.pack('<H', tick)
    out += b'\0'
    return bytes(out)


def _impi(k, env):
    # instrument k = sample k on every key; NNA cut, no fade, filter off
    out = bytearray(b'IMPI')
    out += bytes(13)
    out += bytes([0, 0, 0])
    out += struct.pack('<H', 0)
    out += bytes([0, 60, 128, 32 | 0x80, 0, 0])
    out += struct.pack('<H', 0x0214)
    out += bytes([1, 0])
    out += bytes(26)
    out += bytes([0, 0, 0, 0]) + struct.pack('<H', 0)
    for n in range(120):
        out += bytes([n, k])
    out += _env(env) + _env(None) + _env(None)
    out += bytes(4)
    assert len(out) == 554
    return bytes(out)


def write_it(path, s):
    n_ch = _clamp(s.n_ch, 1, 64)
    pats = s.patterns
    orders = [o for o in s.orders if o < len(pats)][:255]
    ord_bytes = bytes((orders or [0]) + [255])
    smp = s.samples
    packed = [_pack(p, n_ch) for p in pats]
    n_ins = len(smp) if s.envelopes else 0          # instrument mode only for envelopes
    hsize = 192 + len(ord_bytes) + 4 * n_ins + 4 * len(smp) + 4 * len(pats)
    smp_hdr = hsize + 554 * n_ins
    pos = smp_hdr + 80 * len(smp)
    pat_off = []
    for pk in packed:
        pat_off.append(pos)
        pos += 8 + len(pk)
    blobs = [_sample_bytes(sm) for sm in smp]
    data_off = []
    for blob in blobs:
        data_off.append(pos if blob else 0)
        pos += len(blob)

    out = bytearray()
    out += b'IMPM'
    out += _fixed(s.title, 26)
    out += bytes([4, 16])
    out += struct.pack('<HHHH', len(ord_bytes), n_ins, len(smp), len(pats))
    out += struct.pack('<HH', 0x0214, 0x0214)
    out += struct.pack('<HH', s.flags | (0x04 if n_ins else 0), 0)
    out += bytes([_clamp(s.gv, 0, 128), 128, _clamp(s.speed, 1, 31), _clamp(s.tempo, 32, 255), 128, 0])
    out += struct.pack('<HI', 0, 0)
    out += MARK
    out += bytes(_clamp(s.pan[i], 0, 64) if i < n_ch else 32 | 0x80 for i in range(64))
    out += bytes(_clamp(s.chn_vol[i], 0, 64) for i in range(64))
    out += ord_bytes
    out += struct.pack('<%dI' % n_ins, *[hsize + 554 * i for i in range(n_ins)])
    out += struct.pack('<%dI' % len(smp), *[smp_hdr + 80 * i for i in range(len(smp))])
    out += struct.pack('<%dI' % len(pats), *pat_off)
    assert len(out) == hsize
    for i in range(n_ins):
        out += _impi(i + 1, s.envelopes.get(i + 1))
    for sm, off in zip(smp, data_off):
        d = sm['data']
        flg = 0
        n = 0
        if d is not None:
            n = len(d)
            flg = 0x01
            if d.dtype == np.int16:
                flg |= 0x02
            if sm['loop']:
                flg |= 0x10
            if sm['bidi']:
                flg |= 0x40
        out += b'IMPS' + b'\0' * 12 + b'\0'
        out += bytes([sm['gvl'], flg, sm['vol']])
        out += _fixed(sm['name'], 26)
        out += bytes([0x01, 0x00])                  # signed, default pan off
        out += struct.pack('<IIII', n, sm['ls'], sm['le'], sm['c5'])
        out += struct.pack('<III', 0, 0, off)
        out += bytes(4)
    for pk, rows, off in zip(packed, pats, pat_off):
        assert len(out) == off
        out += struct.pack('<HH', len(pk), len(rows)) + bytes(4) + pk
    for blob in blobs:
        out += blob
    tmp = path + '.tmp'
    with open(tmp, 'wb') as f:
        f.write(out)
    os.replace(tmp, path)


# ── front end ───────────────────────────────────────────────────────────────────────────────────────

def detect(b):
    if len(b) > 4 and b[:3] == b'MMD' and b[3] in b'0123C':
        return 'MED'
    if b[:4] == b'MTM\x10':
        return 'MTM'
    if stm_test(b) and b[29] == 2:
        return 'STM'
    return None


LOADERS = {'MED': load_med, 'STM': load_stm, 'MTM': load_mtm}


# ── MOD variants -> a standard MOD (v2.1, 2026-12-20) ────────────────────────────────────────────────────────────────
# mod_player's MOD readers take 31-instrument modules with a channel tag at offset 1080 and count the patterns over
# the song's own orders. Two variants they misread become standard MODs, every note and sample byte kept:
#   M15 / UST  15-instrument Soundtracker / Ultimate Soundtracker (no tag): a 31-instrument M.K. module; Ultimate
#              Soundtracker's effects (1 = arpeggio, 2 = pitch bend) as ProTracker's 0 / 1 / 2, its repeat points
#              (bytes) as words; sample numbers past 15 cleared
#   WOW        Mod's Grave (8-channel patterns behind an M.K. tag, told by the file size): an 8CHN module
# Both get only the patterns their orders play, the orders past the song length cleared, and sample lengths cut to
# the bytes the file holds. Rules from the app's mod_loaders.h: m15_test (mikmod's M15_Test), load_mod's repeat points
# and pattern count; the Mod's Grave size rule is libxmp's / OpenMPT's.

MOD_VARIANT_NAMES = {'M15': '15-instrument Soundtracker', 'UST': 'Ultimate Soundtracker (15-instrument)',
                     'WOW': "Mod's Grave (.wow)"}


def mod_tag_channels(t):
    """channels a MOD tag at offset 1080 gives (the app's mod_sig_channels); 0 = no tag"""
    if t in (b'M.K.', b'M!K!', b'M&K!', b'N.T.', b'FLT4'):
        return 4
    if t in (b'FLT8', b'CD81', b'OKTA', b'OCTA'):
        return 8
    if len(t) != 4:
        return 0
    if 0x31 <= t[0] <= 0x39 and t[1:] == b'CHN':
        return t[0] - 0x30
    if 0x30 <= t[0] <= 0x39 and 0x30 <= t[1] <= 0x39 and t[2:] in (b'CH', b'CN'):
        n = (t[0] - 0x30) * 10 + t[1] - 0x30
        return n if 1 <= n <= 32 else 0
    if t[:3] == b'TDZ' and 0x31 <= t[3] <= 0x39:
        return t[3] - 0x30
    return 0


def m15_test(b):
    """mikmod's M15_Test heuristics, as the app has them: (a 15-instrument module?, Ultimate Soundtracker?)"""
    if len(b) < 600:
        return False, False
    songlen, magic1 = b[470], b[471]
    if magic1 > 127 or not songlen or songlen > magic1:
        return False, False
    ust = False
    for t in range(15):
        h = b[20 + 30 * t:50 + 30 * t]
        if h[24] or h[25] > 64:
            return False, False
        c0 = h[0]
        if c0 == 0x73:                                       # 's'
            if h[:3] != b'st-':
                ust = True
        elif c0 < 0x30 or c0 > 0x39:
            ust = True
        ln, rp, rl = _u16be(h, 22), _u16be(h, 26), _u16be(h, 28)
        if ln > 4999:
            ust = False
            if ln > 32768:
                return False, False
        if not ust:
            return True, False
        if rp + rl > ln + 10:
            return True, True
    return True, ust


def _fit_samples(b, heads, start):
    """sample headers (name, length, finetune, volume, repeat point, repeat length; bytes) -> header bytes + data,
    lengths cut to what the file holds, loops as the app reads them (a repeat point in bytes, a loop past the end)"""
    n = len(b)
    hdr, data, off = bytearray(), bytearray(), start
    for name, ln, ft, vol, rp, rl in heads:
        have = max(0, min(ln, n - off)) & ~1
        data += b[off:off + have]
        off += ln
        loop = False
        if rl > 2 and have:
            if rp + rl > have and rp // 2 + rl <= have:
                rp //= 2
            if rp >= have:
                rl = 0
            elif rp + rl > have:
                rl = have - rp
            loop = rl > 2
        rpw, rlw = (rp // 2, rl // 2) if loop else (0, 1)
        hdr += name + struct.pack('>HBBHH', have // 2, ft, vol, rpw, rlw)
    return hdr, data


def _song_orders(b, pos):
    songlen = max(1, min(128, b[pos]))
    ords = [o for o in b[pos + 2:pos + 2 + songlen] if o < 128] or [0]
    return ords, list(b[pos + 2:pos + 130])


def _pattern_bytes(b, start, npat, size):
    p = bytearray(b[start:start + npat * size])
    return p + bytes(npat * size - len(p))                  # a short last pattern padded with empty rows


def m15_to_mod(b, ust):
    n = len(b)
    ords, table = _song_orders(b, 470)
    heads = []
    for i in range(15):
        h = b[20 + 30 * i:50 + 30 * i]
        heads.append((bytes(h[:22]), _u16be(h, 22) * 2, h[24] & 0x0F, min(64, h[25]),
                      _u16be(h, 26) * (1 if ust else 2), _u16be(h, 28) * 2))
    file_pats = max([o for o in table if o < 128] or [0]) + 1
    if 600 + file_pats * 1024 + sum(h[1] for h in heads) > n + 1024:   # garbage past the song length (the app)
        file_pats = max(ords) + 1
    if 600 + file_pats * 1024 > n:
        raise ValueError('15-instrument module shorter than its patterns')
    pats = _pattern_bytes(b, 600, max(ords) + 1, 1024)
    n_ust = 0
    for o in range(0, len(pats), 4):
        if (pats[o] & 0xF0) | (pats[o + 2] >> 4) > 15:              # no sample 16+ in a 15-instrument module
            pats[o] &= 0x0F
            pats[o + 2] &= 0x0F
        if ust:
            eff, par = pats[o + 2] & 0x0F, pats[o + 3]
            if eff in (0, 3):
                neff, npar = 0, 0
            elif eff == 1:
                neff, npar = 0, par
            elif eff == 2:
                if par & 0x0F:
                    neff, npar = 1, par & 0x0F
                elif par >> 4:
                    neff, npar = 2, par >> 4
                else:
                    neff, npar = 0, 0
            else:
                neff, npar = eff, par
            if (neff, npar) != (eff, par):
                n_ust += 1
                pats[o + 2] = (pats[o + 2] & 0xF0) | neff
                pats[o + 3] = npar
    hdr, data = _fit_samples(b, heads, 600 + file_pats * 1024)
    empty = bytes(22) + struct.pack('>HBBHH', 0, 0, 0, 0, 1)
    out = bytearray(b[:20]) + hdr + empty * 16 + bytes((len(ords), 0x7F)) + bytes(ords) + bytes(128 - len(ords))
    out += b'M.K.' + pats + data
    notes = [f'{len(ords)} orders, {max(ords) + 1} patterns, 15 instruments (16 empty ones added)']
    if ust:
        notes.append(f'{n_ust} Ultimate Soundtracker effects as ProTracker ones; repeat points in bytes -> words')
    return bytes(out), notes


def _mk_layout(b):
    """an M.K. module's layout by its size: (4 or 8 channels, the pattern count that fits it exactly), or (0, count)
    when neither fits; the whole order table's count is tried first (libxmp), then the song's"""
    ords, table = _song_orders(b, 950)
    smp = sum(_u16be(b, 42 + 30 * i) * 2 for i in range(31))
    counts = sorted({max([o for o in table if o < 128] or [0]) + 1, max(ords) + 1}, reverse=True)
    for ch in (4, 8):
        for k in counts:
            if 1084 + k * 256 * ch + smp == len(b):
                return ch, k
    return 0, counts[0]


def _wow_signs(b):
    """what OpenMPT also asks of a Mod's Grave file (a 669 conversion): restart byte 0, every sample at volume 64,
    finetune 0 (measured with openmpt123 --info, 12-20)"""
    if b[951]:
        return False
    return all(not _u16be(b, 42 + 30 * i) or (b[45 + 30 * i] == 64 and not b[44 + 30 * i] & 0x0F) for i in range(31))


def wow_to_mod(b, file_pats):
    ords, _table = _song_orders(b, 950)
    heads = [(bytes(b[20 + 30 * i:42 + 30 * i]), _u16be(b, 42 + 30 * i) * 2, b[44 + 30 * i] & 0x0F,
              min(64, b[45 + 30 * i]), _u16be(b, 46 + 30 * i) * 2, _u16be(b, 48 + 30 * i) * 2) for i in range(31)]
    hdr, data = _fit_samples(b, heads, 1084 + file_pats * 2048)
    out = bytearray(b[:20]) + hdr + bytes((len(ords), b[951])) + bytes(ords) + bytes(128 - len(ords))
    out += b'8CHN' + _pattern_bytes(b, 1084, max(ords) + 1, 2048) + data
    return bytes(out), [f'{len(ords)} orders, {max(ords) + 1} patterns, 8 channels (M.K. -> 8CHN)']


def mod_variant(b, name=''):
    """'M15' / 'UST' / 'WOW' for a module mod_player's MOD readers misread, else None. Mod's Grave: an M.K. module
    whose size is the 8-channel one exactly, with OpenMPT's signs (_wow_signs) unless it is named .wow; a .wow whose
    size fits neither layout is taken as 8 channels too"""
    if len(b) < 600 or detect(b) or b[:4] in (b'IMPM', b'SymM') or b[:17] == b'Extended Module: ' \
            or bytes(b[44:48]) == b'SCRM':
        return None
    low = os.path.basename(name).lower()
    if len(b) >= 1084 and mod_tag_channels(bytes(b[1080:1084])):
        if bytes(b[1080:1084]) == b'M.K.':
            ch, _k = _mk_layout(b)
            wow_name = low.endswith('.wow')
            if (ch == 8 and (wow_name or _wow_signs(b))) or (ch == 0 and wow_name):
                return 'WOW'
        return None
    if not (low.endswith(('.mod', '.m15', '.nst', '.wow')) or low.startswith(('mod.', 'm15.'))):
        return None
    ok, ust = m15_test(b)
    return ('UST' if ust else 'M15') if ok else None


def mod_variant_bytes(b, kind):
    if kind == 'WOW':
        ch, k = _mk_layout(b)
        if ch != 8:                         # a .wow whose size fits no layout exactly: the order table's patterns
            ords, _t = _song_orders(b, 950)
            if 1084 + k * 2048 > len(b):
                k = max(ords) + 1
        return wow_to_mod(b, k)
    return m15_to_mod(b, kind == 'UST')


def mod_out_path(src, kind, b=None):
    """SONG.mod beside the song; SONG_m15.mod / SONG_wow.mod when the song is a .mod itself or a SONG.mod with other
    content is there"""
    base, ext = os.path.splitext(src)
    alt = f'{base}_{"wow" if kind == "WOW" else "m15"}.mod'
    if ext.lower() == '.mod':
        return alt
    out = base + '.mod'
    if os.path.exists(out):
        if b is None:
            with open(src, 'rb') as f:
                b = f.read()
        with open(out, 'rb') as f:
            if f.read() != mod_variant_bytes(b, kind)[0]:
                return alt
    return out


def normalize_mod(src, dst):
    with open(src, 'rb') as f:
        b = f.read()
    kind = mod_variant(b, src)
    if kind is None:
        raise ValueError("not a 15-instrument or Mod's Grave module")
    out, notes = mod_variant_bytes(b, kind)
    if os.path.exists(dst):
        with open(dst, 'rb') as f:
            if f.read() != out:
                raise ValueError(f'{dst} exists with other content: not overwritten')
    else:
        with open(dst, 'wb') as f:
            f.write(out)
    print(f"   {MOD_VARIANT_NAMES[kind]} -> MOD: {'; '.join(notes)} -> {os.path.basename(dst)}")
    return kind


def written_by_fmt2it(path):
    try:
        with open(path, 'rb') as f:
            head = f.read(64)
    except OSError:
        return False
    return head[:4] == b'IMPM' and head[60:64] == MARK


def convert(src, dst):
    with open(src, 'rb') as f:
        b = f.read()
    fmt = detect(b)
    if fmt is None:
        raise ValueError('not a MED (MMD0 MMDC MMD1-3), STM or MTM module')
    s = LOADERS[fmt](b)
    if not s.title:
        s.title = os.path.splitext(os.path.basename(src))[0]
    fix_volume_zero(s)
    end_song_loops(s)
    write_it(dst, s)
    used = sum(1 for sm in s.samples if sm['data'] is not None)
    print(f"   {s.fmt} -> IT: {s.n_ch} ch, {len(s.patterns)} patterns, {len(s.orders)} orders, "
          f"{used}/{len(s.samples)} samples, speed {s.speed}, {s.tempo} BPM -> {os.path.basename(dst)}")
    for note in s.notes:
        print(f"   note: {note}")
    return s


def main(argv):
    if len(argv) < 2 or argv[1] in ('-h', '--help'):
        print(__doc__)
        return 2
    src = argv[1]
    try:
        with open(src, 'rb') as f:
            b = f.read()
    except OSError as e:
        print(f"fmt2it: {src}: {e}", file=sys.stderr)
        return 1
    kind = None if detect(b) else mod_variant(b, src)          # 15-instrument / Mod's Grave -> a standard MOD
    if kind:
        try:
            normalize_mod(src, argv[2] if len(argv) > 2 else mod_out_path(src, kind, b))
        except (ValueError, struct.error, IndexError, OSError) as e:
            print(f"fmt2it: {src}: {e}", file=sys.stderr)
            return 1
        return 0
    dst = argv[2] if len(argv) > 2 else os.path.splitext(src)[0] + '.it'
    if os.path.exists(dst) and not written_by_fmt2it(dst):
        print(f"fmt2it: {dst} exists and was not written by fmt2it: not overwritten", file=sys.stderr)
        return 1
    try:
        convert(src, dst)
    except (ValueError, struct.error, IndexError, OSError) as e:
        print(f"fmt2it: {src}: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
