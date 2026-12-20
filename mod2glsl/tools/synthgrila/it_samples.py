#!/usr/bin/env python3
"""it_samples.py — the sample PCM of an Impulse Tracker module, standalone (no mod_player): IMPS headers + IT2.14 / 2.15
compressed sample data (block-wise bit unpacker, the libmodplug/OpenMPT scheme), plain PCM otherwise.
read_it_samples(path) -> list of dicts: name, data (float64, int8 range like mod_player's loader: 16-bit / 256), is16,
loop_start, loop_len (the active loop: normal loop, else sustain loop), bidi, c5_speed, length, block_check."""
import struct
import numpy as np


def _unpack(src, n, is16, it215):
    """IT2.14/2.15 compressed sample: blocks of 0x8000 (8-bit) / 0x4000 (16-bit) samples, each = u16 byte count + a
    little-endian bit stream; per value a width-switch escape or a delta (2.15: double delta)."""
    out = np.zeros(n, np.int64)
    pos = 0
    done = 0
    bad = 0
    blk_n = 0x4000 if is16 else 0x8000
    top = 17 if is16 else 9
    while done < n:
        if pos + 2 > len(src):
            bad += 1
            break
        blen = struct.unpack_from('<H', src, pos)[0]
        blk = src[pos + 2:pos + 2 + blen]
        pos += 2 + blen
        cnt = min(blk_n, n - done)
        width = top
        acc1 = 0
        acc2 = 0
        bitpos = 0
        nbits = len(blk) * 8
        k = 0

        def read(w):
            nonlocal bitpos
            v = 0
            for b in range(w):
                if bitpos >= nbits:
                    return None
                byte = blk[bitpos >> 3]
                v |= ((byte >> (bitpos & 7)) & 1) << b
                bitpos += 1
            return v

        while k < cnt:
            v = read(width)
            if v is None:
                bad += 1
                break
            if width < 7:
                if v == 1 << (width - 1):
                    nw = read(4 if is16 else 3)
                    if nw is None:
                        bad += 1
                        break
                    nw += 1
                    width = nw if nw < width else nw + 1
                    continue
            elif width < top:
                hi = ((0xFFFF if is16 else 0xFF) >> (top - width)) + (8 if is16 else 4)
                lo = hi - (16 if is16 else 8)
                if lo < v <= hi:
                    nw = v - lo
                    width = nw if nw < width else nw + 1
                    continue
            elif width == top:
                if v >= (0x10000 if is16 else 0x100):
                    width = (v + 1) & 0xFF
                    continue
            else:                                  # invalid width: the value is skipped (libmodplug SkipByte)
                k += 1
                continue
            bits = 16 if is16 else 8
            if width < bits:                       # sign-extend the width-bit value
                shift = bits - width
                v = (v << shift) & ((1 << bits) - 1)
                if v >= 1 << (bits - 1):
                    v -= 1 << bits
                v >>= shift
            else:
                v &= (1 << bits) - 1
                if v >= 1 << (bits - 1):
                    v -= 1 << bits
            acc1 = ((acc1 + v + (1 << (bits - 1))) & ((1 << bits) - 1)) - (1 << (bits - 1))
            acc2 = ((acc2 + acc1 + (1 << (bits - 1))) & ((1 << bits) - 1)) - (1 << (bits - 1))
            out[done + k] = acc2 if it215 else acc1
            k += 1
        done += cnt
    return out, pos, bad


def read_it_samples(path):
    d = open(path, 'rb').read()
    assert d[:4] == b'IMPM', 'not an IT file'
    ordnum, insnum, smpnum = struct.unpack_from('<HHH', d, 0x20)
    offs = struct.unpack_from('<%dI' % smpnum, d, 0xC0 + ordnum + insnum * 4)
    res = []
    for so in offs:
        fl = d[so + 0x12]
        cvt = d[so + 0x2E]
        name = d[so + 0x14:so + 0x2E].split(b'\0')[0].decode('latin-1').strip()
        length, lb, le, c5, slb, sle, ptr = struct.unpack_from('<IIIIIII', d, so + 0x30)
        is16 = bool(fl & 2)
        rec = dict(name=name, is16=is16, c5_speed=c5 or 8363, length=length, block_check='')
        if not (fl & 1) or length == 0:
            rec.update(data=np.zeros(0), loop_start=0, loop_len=0, bidi=False)
            res.append(rec)
            continue
        if fl & 8:
            raw, used, bad = _unpack(d[ptr:], length, is16, bool(cvt & 4))
            rec['block_check'] = 'used %d B%s' % (used, (' BAD %d' % bad) if bad else '')
        else:
            if is16:
                raw = np.frombuffer(d[ptr:ptr + 2 * length], '<i2' if cvt & 1 else '<u2').astype(np.int64)
                if not cvt & 1:
                    raw -= 32768
            else:
                raw = np.frombuffer(d[ptr:ptr + length], 'i1' if cvt & 1 else 'u1').astype(np.int64)
                if not cvt & 1:
                    raw -= 128
        data = raw.astype(np.float64) / (256.0 if is16 else 1.0)
        if fl & 0x10 and le > lb:
            ls, ll, bidi = lb, min(le, length) - lb, bool(fl & 0x40)
        elif fl & 0x20 and sle > slb:
            ls, ll, bidi = slb, min(sle, length) - slb, bool(fl & 0x80)
        else:
            ls, ll, bidi = 0, 0, False
        rec.update(data=data, loop_start=int(ls), loop_len=int(ll), bidi=bidi)
        res.append(rec)
    return res


if __name__ == '__main__':
    import sys
    for i, s in enumerate(read_it_samples(sys.argv[1])):
        x = s['data']
        jumps = float(np.mean(np.abs(np.diff(x)) > 64)) if len(x) > 1 else 0.0
        print('%2d %-28s %6d %s c5 %5d loop %5d+%5d peak %6.1f rms %6.2f big-jumps %.4f %s' % (
            i + 1, s['name'][:28], len(x), '16' if s['is16'] else ' 8', s['c5_speed'], s['loop_start'], s['loop_len'],
            float(np.abs(x).max()) if len(x) else 0.0, float(np.sqrt(np.mean(x * x))) if len(x) else 0.0, jumps, s['block_check']))
