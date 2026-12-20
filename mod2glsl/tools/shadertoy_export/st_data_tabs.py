#!/usr/bin/env python3
"""st_data_tabs.py IN.json OUT.json [--rows A,B,C]: the big const ivec4 tables leave Common and Sound and live in
Buffers A, B and C (user 12-18: "ivec4 tables should be only in tabs esp big ones split across mutliple buffers",
"you can load into slot 0 -> Buffer A, 1 -> Bufer B, 2 -> Buffer C in Sound tab").

  - Each data tab keeps its slice as const ivec4 rows (128-row pieces) and writes it into its own texture:
    one int per pixel as its 4 bytes / 255 (byte 0 = the int's top byte, as _extractByte reads it), exact in
    RGBA8, 16F and 32F, at x DT_X0.., y DT_Y0.. (clear of Buffer A's state, history, scope and spectrum rows).
  - Sound reads A, B, C on its free channels (A stays on iChannel0). Rows that fit no buffer stay in Sound.
  - Buffer A reads its own rows from its const table and relays the pattern rows held by B / C into its
    texture, so the picture (Image, or Buffer D after st_noskip) reads every pattern row through Buffer A.
  - The site compiles Common alone (no iChannels there), and Firefox refuses a function there that calls an undefined
    one. So the Common functions that read the tables are #defines (DT_R_name, all of them in DT_READERS); each tab
    that reads defines its own reader, then `#define dtTexel <that reader>` and `DT_READERS` (user 12-18: "make a
    #define in the common and then redefine it in every buffer").

Library use (mod_player.py, --ivec4-tables): apply(passes, estimate=_angle_private_total, safe=_ANGLE_PRIVATE_SAFE)
-> notes; fix_missing(passes) after st_noskip (a reader for a new pass that reads the tables).
Built JSON: st_data_tabs.py --readers IN.json OUT.json (the #define readers on a JSON built before them)."""
import json
import re
import sys

PATTERN = ['patDict', 'patBitmap', 'patRowSeek', 'rowStartTick', 'patIdx']   # read by Sound, Buffer A and the picture
SOUND_ONLY = ['voxQ', 'vqCodebook', 'vqCodes']                               # read by Sound only
ORDER = PATTERN + SOUND_ONLY
PIECE = 128            # rows per const piece (load time: see mod_player _rechunk_const_arrays)
DT_X0 = 64             # Buffer A: x < NUM_CHANNELS holds the history rows 3..66
DT_Y0 = 3              # Buffer A: rows 0-2 = waveform, spectrum, state
DT_W = 256
DT_MAXROWS = 64 * DT_W // 4   # rows 3..66 (Buffer A's scope history starts at row 70)
ID = {'Buffer A': '4dXGR8', 'Buffer B': 'XsXGR8', 'Buffer C': '4sXGR8'}
PNG = {'Buffer A': '/media/previz/buffer00.png', 'Buffer B': '/media/previz/buffer01.png', 'Buffer C': '/media/previz/buffer02.png'}
STUB = "vec4 dtTexel(int r, int c) { return vec4(0.0); }   // data tabs: this pass reads no table\n"
DEF_RE = r'\bvec4\s+dtTexel\s*\(\s*int\s+\w+\s*,\s*int\s+\w+\s*\)\s*\{'


def _strip(code):
    return re.sub(r'//[^\n]*', '', re.sub(r'/\*.*?\*/', ' ', code, flags=re.S))


def _close(src, i, op, cl):
    """index just past the bracket that closes the one opened right before i"""
    d = 1
    while d and i < len(src):
        d += (src[i] == op) - (src[i] == cl)
        i += 1
    return i


KW = {'if', 'for', 'while', 'switch', 'return', 'else', 'do', 'case'}
TAG = {'Buffer A': 'BufA', 'Buffer B': 'BufB', 'Buffer C': 'BufC', 'Buffer D': 'BufD', 'Image': 'Image', 'Sound': 'Sound', 'Cube A': 'CubeA'}
NONE_READER = ("vec4 dtTexelNone(int r, int c) { return vec4(0.0); }   // data tabs: this pass reads no table\n"
               "#define dtTexel dtTexelNone\nDT_READERS\n")


def _blank(code):
    """comments as spaces, newlines kept: offsets stay those of code"""
    return re.sub(r'/\*.*?\*/|//[^\n]*', lambda m: re.sub(r'[^\n]', ' ', m.group(0)), code, flags=re.S)


def _top_defs(src):
    """[(name, start, end, #if depth)] of the top-level function definitions, in source order"""
    S = _blank(src)
    depth, d = [], 0
    for ch in S:
        depth.append(d)
        d += (ch == '{') - (ch == '}')
    pp, lvl = [], 0
    for m in re.finditer(r'(?m)^[ \t]*#[ \t]*(if|ifdef|ifndef|endif)\b', S):
        lvl += 1 if m.group(1) != 'endif' else -1
        pp.append((m.start(), lvl))
    out = []
    for m in re.finditer(r'\b([A-Za-z_]\w*)\s+([A-Za-z_]\w*)\s*\([^()]*\)\s*\{', S):
        if m.group(1) in KW or m.group(2) in KW or depth[m.start()] != 0:
            continue
        a = m.start()
        q = re.search(r'(?:\b(?:highp|mediump|lowp|precise|invariant)\s+)+$', S[max(0, a - 48):a])
        if q:
            a -= len(q.group(0))
        lv = 0
        for o, v in pp:
            if o > a:
                break
            lv = v
        out.append((m.group(2), a, _close(S, m.end(), '{', '}'), lv))
    return out


def _lift_pp(name, text):
    """a function's inner #if blocks -> (#if-wrapped `#define DT_RX_name_k ...` lines, body lines with DT_RX_name_k)"""
    pre, body, blk, k = [], [], None, 0
    for ln in text.split('\n'):
        t = ln.strip()
        m = re.match(r'#\s*(if|ifdef|ifndef|elif|else|endif)\b', t)
        if not m:
            if blk is None:
                body.append(ln)
            elif t:
                blk[-1][1].append(t)
            continue
        kw = m.group(1)
        if kw in ('if', 'ifdef', 'ifndef'):
            if blk is not None:
                raise ValueError(f"{name}: nested #if in a table reader")
            blk = [(t, [])]
        elif blk is None:
            raise ValueError(f"{name}: #{kw} without #if")
        elif kw != 'endif':
            blk.append((t, []))
        else:
            mac = f"DT_RX_{name}_{k}"
            k += 1
            for d, ls in blk:
                pre.append(d)
                pre.append(f"#define {mac} " + ' '.join(ls))
            if not re.match(r'#\s*else\b', blk[-1][0]):
                pre.append('#else')
                pre.append(f"#define {mac}")
            pre.append('#endif')
            body.append('    ' + mac)
            blk = None
    if blk is not None:
        raise ValueError(f"{name}: #if without #endif")
    return pre, body


def _dict_word(P):
    """getNote's 4 dictionary bytes are the 4 bytes of one int: one fetch and masks (user 12-18 "just fetch an int
    and then use masking & operators")"""
    pat = re.compile(r'int\s+b0\s*=\s*fetchDictByte\(\s*(\w+)\s*\*\s*4\s*\+\s*0\s*\)\s*;(\s*)'
                     r'int\s+b1\s*=\s*fetchDictByte\(\s*\1\s*\*\s*4\s*\+\s*1\s*\)\s*;\s*'
                     r'int\s+b2\s*=\s*fetchDictByte\(\s*\1\s*\*\s*4\s*\+\s*2\s*\)\s*;\s*'
                     r'int\s+b3\s*=\s*fetchDictByte\(\s*\1\s*\*\s*4\s*\+\s*3\s*\)\s*;')
    n = 0
    for p in P:
        src = p.get('code') or ''
        m = re.search(r'\bint\s+fetchDictByte\s*\(\s*int\s+(\w+)\s*\)\s*\{\s*return\s+dtByte\(\s*(DT_\w+)\s*\+\s*\(\s*\1\s*>>\s*4\s*\)'
                      r'\s*,\s*\1\s*&\s*15\s*\)\s*;\s*\}', _blank(src))
        if not m or not pat.search(src):
            continue

        def rep(q):
            v, ws = q.group(1), q.group(2)
            return (f"int dtDw = fetchDictWord({v});   // the 4 bytes of one int: one fetch, then masks{ws}"
                    f"int b0 = (dtDw >> 24) & 255;{ws}int b1 = (dtDw >> 16) & 255;{ws}int b2 = (dtDw >> 8) & 255;{ws}int b3 = dtDw & 255;")
        word = f"\nint fetchDictWord(int i) {{ return dtWord({m.group(2)} + (i >> 2), i & 3); }}   // int i of the dictionary"
        src = src[:m.end()] + word + src[m.end():]
        src, k = pat.subn(rep, src)
        p['code'] = src
        n += k
    return n


def _macroize(P):
    """Common's table readers -> #defines; each reading tab: its reader as dtTexel<TAG>, #define dtTexel, DT_READERS"""
    cs = [p for p in P if p.get('type') == 'common']
    if not cs:
        return []
    C = cs[0]
    src = re.sub(r'(?m)^[ \t]*vec4\s+dtTexel\s*\(\s*int\s+\w+\s*,\s*int\s+\w+\s*\)\s*;[^\n]*\n', '', C.get('code') or '')
    defs = _top_defs(src)
    S = _blank(src)
    names = {d[0] for d in defs}
    refs = {}
    for n, a, e, _ in defs:
        refs.setdefault(n, set()).update(set(re.findall(r'\b[A-Za-z_]\w*\b', S[a:e])) & (names | {'dtTexel'}))
    bad = {'dtTexel'}
    grew = True
    while grew:
        grew = False
        for n, r in refs.items():
            if n not in bad and r & bad:
                bad.add(n)
                grew = True
    bad.discard('dtTexel')
    if not bad:
        return []
    out, pos, order = [], 0, []
    for n, a, e, lv in defs:
        if n not in bad:
            continue
        if lv:
            raise ValueError(f"{n}: a table reader under #if in Common")
        out.append(src[pos:a])
        if out[-1] and not out[-1].endswith('\n'):
            out.append('\n')
        pre, body = _lift_pp(n, '\n'.join(ln.rstrip() for ln in S[a:e].split('\n')))
        body = [ln for ln in body if ln.strip()]
        mac = f"DT_R_{n}"
        order.append(mac)
        out.append(f"// {n}: reads the tables, so a #define, written out in each tab that reads (DT_READERS)\n"
                   + ''.join(x + '\n' for x in pre) + f"#define {mac} \\\n" + ' \\\n'.join(body) + '\n')
        pos = e
    out.append(src[pos:])
    C['code'] = (''.join(out).rstrip('\n')
                 + "\n\n// ── DATA TABS: all the table readers. A tab that reads defines its own reader (Buffer A: its rows + Buffer B's,\n"
                   "//    the picture: Buffer A, Sound: Buffers A, B, C on iChannel0-2), then:  #define dtTexel <that reader>  DT_READERS\n"
                 + f"#define DT_READERS {' '.join(order)}\n")
    left = re.sub(r'(?m)^[ \t]*#[^\n]*$', '', re.sub(r'\\\n', ' ', _blank(C['code'])))
    hit = re.findall(r'\b(' + '|'.join(sorted(bad | {'dtTexel'}, key=len, reverse=True)) + r')\s*\(', left)
    if hit:
        raise ValueError("Common still calls a table reader: " + ", ".join(sorted(set(hit))))
    callre = re.compile(r'\b(' + '|'.join(sorted(bad, key=len, reverse=True)) + r')\s*\(')
    done = []
    for p in P:
        code = p.get('code') or ''
        if p.get('type') == 'common' or not code:
            continue
        uses = bool(callre.search(_blank(code)))
        m = re.search(DEF_RE, code)
        if not uses:
            if STUB in code:
                p['code'] = code.replace(STUB, '', 1)
            continue
        if not m:
            p['code'] = NONE_READER + code
            done.append(p.get('name') + ' (none)')
            continue
        tag = TAG.get(p.get('name'), re.sub(r'\W', '', p.get('name') or 'Pass'))
        e = _close(code, m.end(), '{', '}')
        nl = code.find('\n', e)
        e = len(code) if nl < 0 else nl + 1
        head = code[m.start():m.end()].replace('dtTexel', 'dtTexel' + tag, 1)
        p['code'] = (code[:m.start()] + head + code[m.end():e] + (''if code[e - 1:e] == '\n' else '\n')
                     + f"#define dtTexel dtTexel{tag}   // this tab's reader for Common's DT_READERS\nDT_READERS\n" + code[e:])
        done.append(p.get('name'))
    return done


def _family(name):
    m = re.match(r'^(' + '|'.join(sorted(ORDER, key=len, reverse=True)) + r')(\d*)$', name)
    return (m.group(1), int(m.group(2) or 0)) if m else (None, 0)


def _find_tables(passes):
    """{name: (pass index, start, end, [ivec4(...) texts])} for every table of a known family in Common / Sound"""
    out = {}
    for k, p in enumerate(passes):
        if p.get('type') not in ('common', 'sound'):
            continue
        src = p.get('code') or ''
        for m in re.finditer(r'const\s+ivec4\s+(\w+)\s*\[\s*(\d+)\s*\]\s*=\s*ivec4\s*\[\s*\d*\s*\]\s*\(', src):
            fam, _ = _family(m.group(1))
            if not fam:
                continue
            j = _close(src, m.end(), '(', ')')
            els = re.findall(r'ivec4\s*\([^()]*\)', src[m.end():j - 1])
            if len(els) != int(m.group(2)):
                raise ValueError(f"{m.group(1)}: {len(els)} rows read, {m.group(2)} declared")
            e = src.index(';', j) + 1
            if m.group(1) in out:
                raise ValueError(f"{m.group(1)} is declared twice")
            out[m.group(1)] = (k, m.start(), e, els)
    return out


def _funcs(src, name, ret):
    """[(start, body start, end, args)] of every definition `ret name(...) {...}` (not prototypes), last first"""
    hits = [m for m in re.finditer(r'\b' + ret + r'\s+' + name + r'\s*\(([^()]*)\)\s*\{', src)]
    return [(m.start(), m.end(), _close(src, m.end(), '{', '}'), m.group(1)) for m in reversed(hits)]


def _rewrite(src, tabs, base):
    """the table reads of one pass -> data-tab reads: the standard fetch functions get one-texel bodies, any other
    NAME[expr] becomes dtRow(base + (expr))"""
    names = [n for n in tabs if re.search(r'\b' + n + r'\s*\[', _strip(src))]
    if not names:
        return src
    def chunks_ok(fam, used):
        seq = sorted((n for n in tabs if _family(n)[0] == fam), key=lambda n: _family(n)[1])
        if sorted(used) != sorted(seq):
            return None
        for a, b in zip(seq, seq[1:]):
            if len(tabs[a][3]) != 512 or base[b] != base[a] + 512:
                return None
        return seq[0]
    byte_fns = ['fetchDictByte', 'fetchBitmapByte', 'fetchIdxByte', 'fetchRowSeekByte', 'fetchCodesByte', 'fetchCodebookByte']
    found = [(fn, f) for fn in byte_fns + ['fetchTick', 'voxW'] for f in _funcs(src, fn, 'uint' if fn == 'voxW' else 'int')]
    for fn, f in sorted(found, key=lambda x: -x[1][0]):   # from the end: a rewrite never moves the ones before it
        s, b, e, args = f
        body = _strip(src[b:e - 1])
        used = sorted({n for n in tabs if re.search(r'\b' + n + r'\s*\[', body)})
        if not used:
            continue
        fams = {_family(n)[0] for n in used}
        if len(fams) != 1:
            continue
        first = chunks_ok(fams.pop(), used)
        arg = args.split()[-1] if args.split() else ''
        if not first or not arg:
            continue
        flat = re.sub(r'\s+', '', body)
        B = 'DT_' + first
        if fn in byte_fns and (arg + '>>4') in flat and (arg + '&15') in flat and '_extractByte(v,byteInIvec4)' in flat:
            new = f"\n    return dtByte({B} + ({arg} >> 4), {arg} & 15);   // data tabs\n}}"
        elif fn == 'fetchTick' and (arg + '*2') in flat and 'lo|(hi<<8)' in flat:
            new = (f"\n    int b = {arg} * 2;   // data tabs: 16-bit LE\n"
                   f"    return dtByte({B} + (b >> 4), b & 15) | (dtByte({B} + ((b + 1) >> 4), (b + 1) & 15) << 8);\n}}")
        elif fn == 'voxW' and re.search(r'voxQ\[' + arg + r'>>2\]', flat):
            new = f"\n    return uint(dtWord({B} + ({arg} >> 2), {arg} & 3));   // data tabs\n}}"
        else:
            continue
        src = src[:b] + new + src[e:]
    for n in tabs:                                                    # anything else: the whole row
        res, pos = [], 0
        for m in re.finditer(r'\b' + n + r'\s*\[', src):
            if m.start() < pos:
                continue
            i = _close(src, m.end(), '[', ']')
            res.append(src[pos:m.start()])
            res.append(f"dtRow(DT_{n} + ({src[m.end():i - 1]}))")
            pos = i
        res.append(src[pos:])
        src = ''.join(res)
    return src


def _pieces(prefix, rows):
    """const pieces + the row selector of one tab's slice"""
    out = []
    n = len(rows)
    k = (n + PIECE - 1) // PIECE
    for j in range(k):
        part = rows[j * PIECE:(j + 1) * PIECE]
        out.append(f"const ivec4 {prefix}{j}[{len(part)}] = ivec4[](" + ",".join(part) + ");\n")
    sel = []
    for j in range(k):
        sel.append(f"    {'if' if j == 0 else 'else if'} (i < {(j + 1) * PIECE}) return {prefix}{j}[i{'' if j == 0 else f' - {j * PIECE}'}];\n")
    out.append(f"ivec4 {prefix}Own(int i) {{\n" + "".join(sel) + "    return ivec4(0);\n}\n")
    return "".join(out)


def _ch_free(p, want):
    used = {int(i.get('channel', 0)) for i in (p.get('inputs') or [])}
    for c in want:
        if c not in used:
            return c
    raise ValueError(f"{p.get('name')}: no free channel")


def _ch_of(p, bid):
    for i in (p.get('inputs') or []):
        if i.get('id') == bid and i.get('type') == 'buffer':
            return int(i.get('channel', 0))
    return None


def _build(passes, tabs, order, ends, smp, final=True):
    """passes with the data tabs: ends = {'Buffer A': rows, 'Buffer B': rows, 'Buffer C': rows} (consecutive slices,
    in this order; 0 = tab unused), the rest stays in Sound"""
    import copy
    P = copy.deepcopy(passes)
    rows, base = [], {}
    for n in order:
        base[n] = len(rows)
        rows += tabs[n][3]
    total = len(rows)
    pat_end = max([base[n] + len(tabs[n][3]) for n in order if _family(n)[0] in PATTERN] or [0])
    sl, s = {}, 0
    for t in ('Buffer A', 'Buffer B', 'Buffer C'):
        e = min(total, s + max(0, ends.get(t, 0)))
        sl[t] = (s, e)
        s = e
    tail = (s, total)
    if sl['Buffer A'][1] - sl['Buffer A'][0] > DT_MAXROWS or max(sl['Buffer A'][1], pat_end) > DT_MAXROWS:
        raise ValueError("Buffer A's data region holds at most %d rows" % DT_MAXROWS)
    for t in ('Buffer B', 'Buffer C'):
        if sl[t][1] - sl[t][0] > DT_MAXROWS:
            raise ValueError(f"{t}'s data region holds at most {DT_MAXROWS} rows")
    if final and pat_end > sl['Buffer C'][1]:
        raise ValueError("the pattern rows do not fit Buffers A-C (the picture reads them through Buffer A)")
    # ── Common: tables out, the reader helpers in ──
    by = {}
    for n in order:
        by.setdefault(tabs[n][0], []).append(n)
    ci = [k for k, p in enumerate(P) if p.get('type') == 'common'][0]
    defs = [f"#define DT_X0 {DT_X0}\n#define DT_Y0 {DT_Y0}\n#define DT_W {DT_W}\n"]
    for t in ('Buffer A', 'Buffer B', 'Buffer C'):
        defs.append(f"#define DT_END_{t[-1]} {sl[t][1]}\n")
    for n in order:
        defs.append(f"#define DT_{n} {base[n]}\n")
    helper = ("// ── DATA TABS (--ivec4-tables, user 12-18): the big ivec4 tables live in Buffers A, B, C as const rows written into\n"
              "//    their textures (1 int per pixel, its 4 bytes / 255, byte 0 = top byte); Sound reads them on its channels,\n"
              f"//    the picture through Buffer A. {total} rows: A {sl['Buffer A'][0]}-{sl['Buffer A'][1]}, B {sl['Buffer B'][0]}-{sl['Buffer B'][1]}, "
              f"C {sl['Buffer C'][0]}-{sl['Buffer C'][1]}, Sound {tail[0]}-{tail[1]}.\n"
              + "".join(defs) +
              "ivec2 dtPix(int q) { return ivec2(DT_X0 + (q & (DT_W - 1)), DT_Y0 + q / DT_W); }\n"
              "vec4 dtTexel(int r, int c);   // per pass: int c of row r as 4 bytes / 255\n"
              "vec4 dtBytes(ivec4 v, int c) {\n"
              "    int w = c == 0 ? v.x : (c == 1 ? v.y : (c == 2 ? v.z : v.w));\n"
              "    return vec4(float((w >> 24) & 255), float((w >> 16) & 255), float((w >> 8) & 255), float(w & 255)) / 255.0;\n"
              "}\n"
              "int dtByte(int r, int b) {   // byte b (0..15) of row r, as _extractByte numbers them\n"
              "    vec4 t = dtTexel(r, b >> 2) * 255.0 + 0.5;\n"
              "    int k = b & 3;\n"
              "    return int(k == 0 ? t.x : (k == 1 ? t.y : (k == 2 ? t.z : t.w)));\n"
              "}\n"
              "int dtWord(int r, int c) {\n"
              "    ivec4 t = ivec4(dtTexel(r, c) * 255.0 + 0.5);\n"
              "    return int((uint(t.x) << 24) | (uint(t.y) << 16) | (uint(t.z) << 8) | uint(t.w));\n"
              "}\n"
              "ivec4 dtRow(int r) { return ivec4(dtWord(r, 0), dtWord(r, 1), dtWord(r, 2), dtWord(r, 3)); }\n")
    for k, names in by.items():
        src = P[k]['code']
        spans = sorted((tabs[n][1], tabs[n][2], n) for n in names)
        out, pos = [], 0
        for a, b, n in spans:
            out.append(src[pos:a])
            out.append(f"// {n}[{len(tabs[n][3])}]: data tab rows {base[n]}-{base[n] + len(tabs[n][3])}\n")
            pos = b
        out.append(src[pos:])
        src = ''.join(out)
        if k == ci:
            a = spans[0][0]
            src = src[:a] + helper + src[a:]
        P[k]['code'] = src
    if ci not in by:
        P[ci]['code'] = helper + P[ci]['code']
    for p in P:
        if p.get('code'):
            p['code'] = _rewrite(p['code'], tabs, base)
    left = [n for n in tabs for p in P if re.search(r'\b' + n + r'\s*\[', _strip(p.get('code') or ''))]
    if left:
        raise ValueError("table reads left: " + ", ".join(sorted(set(left))))
    # ── the data tabs ──
    def slice_rows(t):
        a, b = sl[t]
        return rows[a:b]
    def reader(own, chans, tail_on):
        """dtTexel: own = (prefix, start row) or None; chans = [(end row, channel, first row)] for texture slices"""
        ln = ["vec4 dtTexel(int r, int c) {\n"]
        if own:
            ln.append(f"    if (r < {own[2]}) return dtBytes({own[0]}Own(r - {own[1]}), c);\n")
        for end, ch, first in chans:
            ln.append(f"    if (r < {end}) return texelFetch(iChannel{ch}, dtPix((r - {first}) * 4 + c), 0);\n")
        if tail_on:
            ln.append(f"    return dtBytes(dtSOwn(r - {tail[0]}), c);\n")
        else:
            ln.append("    return vec4(0.0);\n")
        ln.append("}\n")
        return "".join(ln)
    writer = ("void mainImage(out vec4 O, in vec2 C) {\n"
              "    ivec2 p = ivec2(C) - ivec2(DT_X0, DT_Y0);\n"
              "    int q = p.y * DT_W + p.x;\n"
              "    O = vec4(0.0);\n"
              "    if (p.x < 0 || p.x >= DT_W || p.y < 0 || q >= {N} * 4) return;\n"
              "    O = dtBytes({P}Own(q >> 2), q & 3);   // this tab's row q >> 2, int q & 3\n"
              "}\n")
    notes = []
    names = {p.get('name'): p for p in P}
    A = names['Buffer A']
    a0, a1 = sl['Buffer A']
    texA = max(a1, pat_end)
    chA = []
    for t in ('Buffer B', 'Buffer C'):
        s0, s1 = sl[t]
        if s1 > s0 and s0 < pat_end:          # B / C hold pattern rows: Buffer A reads them and relays them
            c = _ch_of(A, ID[t])
            if c is None:
                c = _ch_free(A, (1, 2))
                A['inputs'] = (A.get('inputs') or []) + [{"channel": c, "id": ID[t], "filepath": PNG[t], "type": "buffer", "sampler": smp}]
            chA.append((s1, c, s0))
    hits = list(re.finditer(r'\bvoid\s+mainImage\s*\(', A['code']))
    if len(hits) != 1:
        raise ValueError("Buffer A: mainImage not found once")
    code = A['code'][:hits[0].start()] + "void _dtA_main(" + A['code'][hits[0].end():]
    A['code'] = ("// ── DATA TAB: table rows %d-%d (const) + pattern rows %d-%d relayed from Buffer B / C for the picture ──\n"
                 % (a0, a1, a1, max(a1, texA))
                 + _pieces('dtA', slice_rows('Buffer A')) + reader(('dtA', a0, a1), chA, False) + code
                 + "\n// data rows first (every frame, also during the loading splash), then Buffer A as before\n"
                 + "void mainImage(out vec4 O, in vec2 C) {\n"
                 + "    ivec2 p = ivec2(C) - ivec2(DT_X0, DT_Y0);\n"
                 + "    int q = p.y * DT_W + p.x;\n"
                 + f"    if (p.x >= 0 && p.x < DT_W && p.y >= 0 && q < {texA} * 4) {{ O = dtTexel(q >> 2, q & 3); return; }}\n"
                 + "    _dtA_main(O, C);\n"
                 + "}\n")
    notes.append(f"Buffer A rows {a0}-{a1}" + (f" + relay {a1}-{texA}" if texA > a1 else ""))
    for t in ('Buffer B', 'Buffer C'):
        s0, s1 = sl[t]
        if s1 <= s0:
            continue
        hdr = (f"// *** DATA TAB: keep it *** table rows {s0}-{s1} (const ivec4) written into this buffer every frame;\n"
               "// Sound reads them here, the picture through Buffer A.\n")
        body = _pieces('dt' + t[-1], slice_rows(t)) + STUB + writer.replace('{N}', str(s1 - s0)).replace('{P}', 'dt' + t[-1])
        if t in names:
            names[t]['code'] = hdr + body
        else:
            bi = [k for k, p in enumerate(P) if p.get('name') == 'Buffer B']
            at = (bi[0] + 1) if bi else 0
            P.insert(at, {"outputs": [{"channel": 0, "id": ID[t]}],
                          "inputs": [{"channel": 3, "id": ID[t], "filepath": PNG[t], "type": "buffer", "sampler": smp}],
                          "code": hdr + body, "name": t, "description": "", "type": "buffer"})
            names[t] = P[at]
        notes.append(f"{t} rows {s0}-{s1}")
    S = [p for p in P if p.get('type') == 'sound'][0]
    chS = []
    for t in ('Buffer A', 'Buffer B', 'Buffer C'):
        s0, s1 = sl[t]
        if s1 <= s0:
            continue
        c = _ch_of(S, ID[t])
        if c is None:
            c = _ch_free(S, (1, 2, 0, 3))
            S['inputs'] = (S.get('inputs') or []) + [{"channel": c, "id": ID[t], "filepath": PNG[t], "type": "buffer", "sampler": smp}]
        chS.append((s1, c, s0))
    tail_on = tail[1] > tail[0]
    S['code'] = (("// ── DATA TABS: table rows from Buffers A, B, C" + (f"; rows {tail[0]}-{tail[1]} stay here" if tail_on else "") + " ──\n")
                 + (_pieces('dtS', rows[tail[0]:tail[1]]) if tail_on else "") + reader(None, chS, tail_on) + S['code'])
    if tail_on:
        notes.append(f"Sound keeps rows {tail[0]}-{tail[1]}")
    for p in P:                                   # the picture reads the pattern rows through Buffer A
        if p is A or p is S or p.get('name') in ('Buffer B', 'Buffer C') or p.get('type') not in ('image', 'buffer', 'cubemap'):
            continue
        if re.search(DEF_RE, p.get('code') or ''):
            continue
        c = _ch_of(p, ID['Buffer A'])
        if c is not None and re.search(r'\b(getNote|fetch\w*Byte|fetchTick)\s*\(', _strip(p.get('code') or '')):
            p['code'] = (f"vec4 dtTexel(int r, int c) {{ return texelFetch(iChannel{c}, dtPix(r * 4 + c), 0); }}   "
                         f"// data tabs: pattern rows 0-{texA} through Buffer A\n") + p['code']
            notes.append(f"{p.get('name')} reads them through Buffer A (iChannel{c})")
        else:
            p['code'] = STUB + p['code']
    _dict_word(P)
    _macroize(P)
    return P, notes, total


def fix_missing(passes):
    """after st_noskip: an empty reader + DT_READERS for a pass that calls a table reader and has none"""
    cs = [p for p in passes if p.get('type') == 'common']
    if not cs or 'DT_READERS' not in (cs[0].get('code') or ''):
        return 0
    names = re.findall(r'#define DT_R_(\w+) ', cs[0]['code'])
    if not names:
        return 0
    callre = re.compile(r'\b(' + '|'.join(sorted(names, key=len, reverse=True)) + r')\s*\(')
    n = 0
    for p in passes:
        code = p.get('code') or ''
        if p.get('type') != 'common' and 'DT_READERS' not in code and callre.search(_blank(code)):
            p['code'] = NONE_READER + code
            n += 1
    return n


def apply(passes, estimate=None, safe=122880, rows=None, log=print):
    """in place; returns notes. estimate(passes, ('Common', tab)) -> bytes sizes the slices; rows = (a, b, c) fixes them"""
    tabs = _find_tables(passes)
    if not tabs:
        return []
    order = sorted(tabs, key=lambda n: (ORDER.index(_family(n)[0]), _family(n)[1]))
    names = {p.get('name') for p in passes}
    if 'Buffer B' in names:
        b = [p for p in passes if p.get('name') == 'Buffer B'][0]
        if 'DELETE THIS TAB' not in (b.get('code') or ''):
            raise ValueError("Buffer B is a picture buffer here")
    if 'Buffer C' in names:
        raise ValueError("Buffer C is a picture buffer here")
    smp = None
    for p in passes:
        for i in (p.get('inputs') or []):
            if i.get('type') == 'buffer' and i.get('sampler'):
                smp = i['sampler']
                break
        if smp:
            break
    smp = smp or {"filter": "linear", "wrap": "clamp", "vflip": "true", "srgb": "false", "internal": "byte"}
    total = sum(len(tabs[n][3]) for n in order)
    tnames = ('Buffer A', 'Buffer B', 'Buffer C')
    if rows:
        ends = dict(zip(tnames, rows))
    else:
        if estimate is None:
            raise ValueError("no estimate and no --rows")
        P0, _, _ = _build(passes, tabs, order, {'Buffer A': 1, 'Buffer B': 1, 'Buffer C': 1}, smp, final=False)
        base0 = {t: estimate(P0, ('Common', t)) for t in tnames}
        P1, _, _ = _build(passes, tabs, order, {'Buffer A': 1 + PIECE, 'Buffer B': 1, 'Buffer C': 1}, smp, final=False)
        per = max(16.0, (estimate(P1, ('Common', 'Buffer A')) - base0['Buffer A']) / float(PIECE))
        ends = {t: max(0, min(DT_MAXROWS, int((safe - base0[t]) / per) - 8)) for t in tnames}
    for _ in range(6):
        P, notes, _ = _build(passes, tabs, order, ends, smp)
        if estimate is None:
            break
        over = {t: estimate(P, ('Common', t)) - safe for t in [p.get('name') for p in P if p.get('type') != 'common' and p.get('code')]}
        bad = {t: v for t, v in over.items() if v > 0 and t in tnames}
        if not bad:
            break
        for t, v in bad.items():
            ends[t] = max(0, ends[t] - int(v / 16.0) - 16)
    passes[:] = P
    log("   \U0001f5c2  data tabs: %d ivec4 rows out of Common/Sound: %s" % (total, "; ".join(notes)))
    return notes


def main():
    a = sys.argv[1:]
    rows = None
    if '--rows' in a:
        i = a.index('--rows')
        rows = tuple(int(x) for x in a[i + 1].split(','))
        del a[i:i + 2]
    J = json.load(open(a[0]))
    if '--readers' in sys.argv:
        print('dict word reads:', _dict_word(J['renderpass']), '| DT_READERS in:', ', '.join(_macroize(J['renderpass'])))
    else:
        apply(J['renderpass'], rows=rows or (2200, 3000, 3000))
    fix_missing(J['renderpass'])
    json.dump(J, open(a[1], 'w'), separators=(',', ':'))
    print(a[1])


if __name__ == '__main__':
    main()
