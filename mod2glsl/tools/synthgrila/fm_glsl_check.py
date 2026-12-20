#!/usr/bin/env python3
"""fm_glsl_check.py OUTDIR — the emitted fmSample() (fm_bake.emit_fm_glsl) against the CPU twin resynth_fm(): records built
from tinysynth presets covering every routing (FM g1, FM into op 2 g3, AM g11), every wave (incl. w9999, n0, n1) and pitch
envelopes; glslang ES 3.00 compile + a GPU render (moderngl) of P = 0..N-1, looping off and on."""
import os
import subprocess
import sys

sys.path[:0] = [os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))]  # the package's mod2glsl/
import moderngl  # noqa: E402
import numpy as np  # noqa: E402
import fm_bake as fb  # noqa: E402

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
P = fb.presets()
want = []
need = {'g3': None, 'g11': None, 'n0': None, 'n1': None, 'w9999': None, 'pitch': None, '3op': None}
for name, t in P:
    ws = {o['w'] for o in t}
    gs = {o['g'] for o in t}
    if need['g3'] is None and 3 in gs: need['g3'] = name
    if need['g11'] is None and 11 in gs: need['g11'] = name
    if need['n0'] is None and 'n0' in ws: need['n0'] = name
    if need['n1'] is None and 'n1' in ws: need['n1'] = name
    if need['w9999'] is None and 'w9999' in ws: need['w9999'] = name
    if need['pitch'] is None and any(o['p'] != 1 for o in t): need['pitch'] = name
    if need['3op'] is None and len(t) >= 3: need['3op'] = name
names = ['Acoustic Grand Piano', 'Harpsichord', 'Clavi'] + [v for v in need.values() if v]
names = list(dict.fromkeys(names))
recs = []
for k, nm in enumerate(names):
    t = dict(P)[nm]
    r = fb._from_preset(nm, t, 0.004 + 0.003 * k, 44100.0, fb.SR, 0.35)
    r['env_scale'] = 0.7
    recs.append(r)
print('records:', names)
N = 4096
glsl = fb.emit_fm_glsl(recs)
fs = ('#version 330 core\nout vec4 fc;\nuniform int fi;\nuniform int loopOn;\nuniform float P0;\n' + glsl +
      '\nvoid main(){ float P = P0 + floor(gl_FragCoord.x); fc = vec4(fmSample(fi, P, loopOn != 0), 0.0, 0.0, 1.0); }\n')
es = ('#version 300 es\nprecision highp float;\nprecision highp int;\nout vec4 fc;\nuniform int fi;\nuniform int loopOn;\nuniform float P0;\n'
      + glsl + '\nvoid main(){ float P = P0 + floor(gl_FragCoord.x); fc = vec4(fmSample(fi, P, loopOn != 0), 0.0, 0.0, 1.0); }\n')
open(os.path.join(out, 'fm_check.frag'), 'w').write(es)
r = subprocess.run(['glslangValidator', os.path.join(out, 'fm_check.frag')], capture_output=True, text=True)
print('glslang ES 3.00:', 'OK' if r.returncode == 0 else r.stdout[-800:])
ctx = moderngl.create_standalone_context(require=330)
pr = ctx.program(vertex_shader='#version 330 core\nin vec2 p; void main(){ gl_Position = vec4(p, 0.0, 1.0); }\n', fragment_shader=fs)
q = ctx.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, 1], dtype='f4').tobytes())
va = ctx.vertex_array(pr, [(q, '2f', 'p')])
tex = ctx.texture((N, 1), 4, dtype='f4')
fbo = ctx.framebuffer(color_attachments=[tex])
worst = 0.0
for k, rec in enumerate(recs):
    for loop in (0, 1):
        for P0 in (0.0, 20000.0):
            pr['fi'].value = k
            pr['loopOn'].value = loop
            pr['P0'].value = P0
            fbo.use()
            ctx.viewport = (0, 0, N, 1)
            va.render(moderngl.TRIANGLE_STRIP)
            g = np.frombuffer(fbo.read(components=4, dtype='f4'), dtype='f4').reshape(N, 4)[:, 0]
            c = fb.resynth_fm(rec, N, looping=bool(loop), P0=P0)
            err = float(np.abs(g - c).max()) / (float(np.abs(c).max()) + 1e-9)
            worst = max(worst, err)
            print('%-28s loop %d P0 %6.0f  peak %.3f  max|gpu-cpu|/peak %.2e' % (rec['preset'][:28], loop, P0, float(np.abs(c).max()), err))
print('WORST %.2e' % worst)
