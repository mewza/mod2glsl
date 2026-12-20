#!/usr/bin/env python3
"""st_compact_json.py IN.json OUT.json: a smaller Shadertoy json with the same code (no sound change).

--shadertoy builds call compact_json() at the very end, after the branding (user 2026-12-19: "make it default
for --shadertoy"): <base>-glsl_shadertoy.json -> <base>-glsl_shadertoy_small.json, the one to import.

Per tab: the header block (lines 1-16) stays as it is, and in Common the settings section too (START_VIEW,
ENABLE_*, MASTER_GAIN, PRE_FAT_GAIN). Everything else loses its comments, indentation, blank lines and the
spaces next to operators (never on # lines or macro continuations), and the data rows are written K(a,b,c,d)
with `#define K ivec4` (still ivec4 tables). Checks: the code without comments and whitespace is identical
before and after (K expanded), else nothing is written. The command line refuses an existing OUT.
"""
import json
import os
import re
import sys

KEEP = 16
PUNCT = set('{}()[];,=+-*/<>!&|?:%^~.')
BAD = {'++', '--', '+=', '-=', '*=', '/=', '%=', '<=', '>=', '==', '!=', '&&', '||', '^^', '<<', '>>', '&=', '|=',
       '^=', '/*', '*/', '//'}
ROW = re.compile(r'ivec4\((-?\d+),(-?\d+),(-?\d+),(-?\d+)\)')
SETTINGS = re.compile(r'#define (START_VIEW|ENABLE_)|MASTER_GAIN =|PRE_FAT_GAIN =')
MACRO = 'K'


def strip_comments(text):
    out = []
    i = 0
    n = len(text)
    while i < n:
        if text.startswith('//', i):
            j = text.find('\n', i)
            i = n if j < 0 else j
        elif text.startswith('/*', i):
            j = text.find('*/', i + 2)
            j = n if j < 0 else j + 2
            out.append('\n' * text.count('\n', i, j) or ' ')
            i = j
        else:
            out.append(text[i])
            i += 1
    return ''.join(out)


def squeeze(line):
    line = re.sub(r'[ \t]+', ' ', line)
    out = []
    for k, ch in enumerate(line):
        if ch == ' ' and out and k + 1 < len(line):
            a = out[-1]
            b = line[k + 1]
            if (a in PUNCT or b in PUNCT) and (a + b) not in BAD:
                continue
        out.append(ch)
    return ''.join(out)


def compact(code, keep):
    lines = code.split('\n')
    head = lines[:keep]
    body = strip_comments('\n'.join(lines[keep:])).split('\n')
    out = []
    cont = False
    for raw in body:
        s = raw.strip()
        if not s:
            if cont:
                out.append(s)
            continue
        if s.startswith('#') or cont:
            out.append(re.sub(r'[ \t]+', ' ', s))
        else:
            out.append(squeeze(s))
        cont = s.endswith('\\')
    text = '\n'.join(out)
    if ROW.search(text):
        if re.search(r'\b' + MACRO + r'\b', '\n'.join(lines)):
            raise ValueError('the macro name %s is already used' % MACRO)
        text = '#define ' + MACRO + ' ivec4\n' + ROW.sub(MACRO + r'(\1,\2,\3,\4)', text)
    return '\n'.join(head) + '\n' + text


def bare(code, expand):
    t = strip_comments(code)
    if expand:
        t = t.replace('#define ' + MACRO + ' ivec4\n', '', 1)
        t = re.sub(r'\b' + MACRO + r'\(', 'ivec4(', t)
    return re.sub(r'\s+', '', t)


def compact_json(src, dst, overwrite=False, log=print):
    """Writes dst, returns (bytes in, bytes out). ValueError (nothing written) when a tab's code would change."""
    if os.path.exists(dst) and not overwrite:
        raise ValueError('refusing: %s exists' % dst)
    with open(src) as f:
        j = json.load(f)
    for rp in j['renderpass']:
        name = rp.get('name') or rp.get('type')
        code = rp['code']
        keep = KEEP
        if name == 'Common':
            top = code.split('\n')[:200]
            hits = [k for k, l in enumerate(top) if SETTINGS.search(l)]
            if hits:
                keep = max(keep, hits[-1] + 1)
        new = compact(code, keep)
        if bare(code, False) != bare(new, True):
            raise ValueError('%s: the code changed, nothing written' % name)
        if log:
            log('   %-9s %7d -> %7d B (kept lines 1-%d as they are)' % (name, len(code), len(new), keep))
        rp['code'] = new
    tmp = dst + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(j, f, separators=(',', ':'))
    os.replace(tmp, dst)
    n0 = os.path.getsize(src)
    n1 = os.path.getsize(dst)
    if log:
        log('   %s: %d -> %d B (%.1f %%)' % (os.path.basename(dst), n0, n1, 100.0 * n1 / n0))
    return n0, n1


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    try:
        compact_json(sys.argv[1], sys.argv[2])
    except ValueError as e:
        sys.exit(str(e))


if __name__ == '__main__':
    main()
