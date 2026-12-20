#!/usr/bin/env python3
"""tinysynth_tables.py SRC.js OUT.json — the GM timbre tables of g200kg/webaudio-tinysynth (Apache-2.0,
https://github.com/g200kg/webaudio-tinysynth) as JSON: program names (128), program1 (FM timbres, quality 1),
drummap names (notes 35-81) and drummap1, each operator with tinysynth's defaults filled in."""
import json
import re
import sys

DEFAULTS = {"g": 0, "w": "sine", "t": 1, "f": 0, "v": 0.5, "a": 0, "h": 0.01, "d": 0.01, "s": 0, "r": 0.05, "p": 1, "q": 1, "k": 0}


def block(src, key):
    i = src.index(key + ':[') + len(key) + 1
    depth = 0
    for j in range(i, len(src)):
        c = src[j]
        if c == '[':
            depth += 1
        elif c == ']':
            depth -= 1
            if depth == 0:
                return src[i:j + 1]
    raise ValueError(key)


def to_json(js):
    js = re.sub(r'/\*.*?\*/', '', js, flags=re.S)
    js = re.sub(r'//[^\n]*', '', js)
    js = re.sub(r'([{,]\s*)([A-Za-z_]\w*)\s*:', r'\1"\2":', js)
    js = re.sub(r'(?<![\w.])(-?)\.(\d)', r'\g<1>0.\2', js)
    js = re.sub(r',\s*([}\]])', r'\1', js)
    return json.loads(js)


def fill(timbre):
    if timbre is None:
        return None
    return [{**DEFAULTS, **op} for op in timbre]


src = open(sys.argv[1], encoding='utf-8').read()
names = [p['name'] for p in to_json(block(src, 'program'))]
prog1 = [fill(t) for t in to_json(block(src, 'program1'))]
drum_names = to_json(block(src, 'drummap'))
drum_names = [d['name'] if isinstance(d, dict) else d for d in drum_names]
drum1 = [fill(t) for t in to_json(block(src, 'drummap1'))]
out = {"source": "g200kg/webaudio-tinysynth (Apache-2.0) https://github.com/g200kg/webaudio-tinysynth",
       "defaults": DEFAULTS, "program_names": names, "program1": prog1, "drum_first_note": 35,
       "drum_names": drum_names, "drummap1": drum1}
json.dump(out, open(sys.argv[2], 'w', encoding='utf-8'), indent=1)
waves = sorted({op['w'] for t in prog1 + drum1 if t for op in t})
nops = sorted({len(t) for t in prog1 + drum1 if t})
print('programs', len(names), len(prog1), '| drums', len(drum_names), len(drum1), '| waves', waves, '| operators per timbre', nops)
print('first:', names[0], prog1[0])
print('drum 0:', drum_names[0], drum1[0])
