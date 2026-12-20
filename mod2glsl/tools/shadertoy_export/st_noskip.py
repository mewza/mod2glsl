#!/usr/bin/env python3
"""st_noskip.py IN.json OUT.json [--gate "Buffer B,Buffer C"|auto] [--image-to-d [SCALE]] [--bands N] [--maxw W] [--div-fast 3] [--div-slow 2]
                               [--reconstruct] [--no-stars]
A Shadertoy export whose audio skips / picture stutters. Shadertoy's Sound tab is rendered ONCE at compile and played from a buffer
(effect.js), but Shadertoy never caps the frame rate: on a 120 Hz Mac a heavy picture keeps the GPU busy on every refresh and Firefox's
playback drops buffers (measured 2026-11-10: the per-refresh GPU burst must fit one refresh, ~8 ms). This rewrites the import JSON so
the heavy passes render on every DIV-th refresh and HOLD their last frame in between.
  --gate A,B,..    those buffers render on every DIV-th refresh and copy their previous frame otherwise; each must already read itself on
                   some channel (self-feedback). "auto" = every self-reading buffer except Buffer A (mod2glsl's engine state).
                   The top scanline always renders (mod2glsl keeps click / orbit state pixels there).
  --image-to-d S   the Image pass moves to Buffer D, gated the same way; S < 1 draws it at S of the canvas in D's lower-left corner and the
                   new Image upsamples it (one bilinear tap). Needs Buffer D free and one free channel on the Image (an input the code never
                   references is dropped to make room).
  --bands N        with --image-to-d: Buffer D renders in N horizontal bands on N consecutive refreshes (band k on refresh phase k), the
                   gated buffers on the phase after them, so no single refresh carries more than one band's work. Phases wrap at SR_DIV.
  --reconstruct    with --image-to-d S < 1: jittered small render + full-size accumulation in Buffer D (modest gain; see the memory notes).
  --no-stars       mid2glsl's star field removed (else its cells are sized to the render so they do not pop).
  --maxw W         sets VIZ_RENDER_MAX_W (mod2glsl's --render-max-width: the raymarched scene buffers draw at most W px wide).
  DIV = --div-fast on a display refreshing above ~69 Hz (iTimeDelta < 14.5 ms), --div-slow below: 3 / 2 = 40 fps on 120 Hz, 30 fps on 60 Hz.
Library use (mod_player.py): apply(J, gate='auto', image_to_d=True, scale=1.0, bands=2, maxw=820, div_fast=3, div_slow=2) -> notes.
Every edit is announced; nothing else in the JSON changes. The output gets a fresh id (-1). Verify with webgl_check.py (Chrome) and
--browser firefox. 2026-11-10."""
import json, re, sys

SAMP = {"filter": "linear", "wrap": "clamp", "vflip": "true", "srgb": "false", "internal": "byte"}
BUF = {"4dXGR8": 0, "XsXGR8": 1, "4sXGR8": 2, "XdfGR8": 3}        # Shadertoy's fixed buffer ids A..D (an unknown id = "mBuffers[e] is undefined" on import)
D_ID, C_ID = "XdfGR8", "4sXGR8"

def bufin(bid, ch):
    return {"channel": ch, "type": "buffer", "id": bid, "filepath": "/media/previz/buffer%02d.png" % BUF[bid], "sampler": dict(SAMP), "published": 1}

def strip_comments(code):
    code = re.sub(r'/\*.*?\*/', ' ', code, flags=re.S)
    return re.sub(r'//[^\n]*', ' ', code)

def entry(code):
    """the real mainImage: the LAST definition (mod2glsl renames inner ones with #define mainImage ...); the coord type may be a macro
    (mid2glsl's `A I`). Returns (out name, coord name, index just past the opening brace)."""
    ms = list(re.finditer(r'void\s+mainImage\s*\(\s*out\s+vec4\s+(\w+)\s*,\s*(?:in\s+)?\w+\s+(\w+)\s*\)\s*\{', code))
    if not ms: raise ValueError("no 'void mainImage(out vec4 X, in vec2 Y) {' found")
    m = ms[-1]
    return m.group(1), m.group(2), m.end()

def div_def(div_fast, div_slow):
    return (f"#ifndef SR_DIV\n#define SR_DIV (iTimeDelta < 0.0145 ? {div_fast} : {div_slow})   // st_noskip: render on every SR_DIV-th refresh "
            f"({div_fast} on a 120 Hz display, {div_slow} on 60 Hz), hold the frame in between; 1 = every refresh\n#endif\n")

def gate_pass(p, self_ch, div_fast, div_slow, phase=0, nbands=1):
    """phase: the refresh (iFrame % SR_DIV) this pass renders on; nbands > 1: band k of the rows renders on phase k. Both wrap at SR_DIV
    (a 60 Hz display has fewer phases)."""
    code = p['code']
    O, C, at = entry(code)
    if nbands > 1:
        # mouse button down (camera drags): every band renders on phase 0, so one camera for the whole picture, no seam (12-18)
        cond = f"(iFrame % SR_DIV) != (iMouse.z > 0.0 ? 0 : min(int({C}.y * {nbands}.0 / iResolution.y), {nbands - 1}) % SR_DIV)"
        why = f"band k of {nbands} renders on refresh phase k, all of them on phase 0 while the mouse button is down (no seam)"
    else:
        cond = f"(iFrame % SR_DIV) != ({phase} % SR_DIV)" if phase else "(iFrame % SR_DIV) != 0"
        why = f"renders on refresh phase {phase}"
    # a pass that reads itself keeps state (feedback, click / orbit pixels): its top scanline runs on every refresh.
    # No state (the picture): every row holds, else the top line runs ahead of the held picture and flickers (12-18)
    keeps_state = re.search(r'\biChannel%d\b' % self_ch, strip_comments(code)) is not None
    top = f" && int({C}.y) != int(iResolution.y) - 1" if keeps_state else ""
    rows = "the top scanline (state pixels) always runs" if keeps_state else "every row, the top line too (no state here)"
    hold = (f"\n    if (iFrame > 1 && {cond}{top}) {{ {O} = texelFetch(iChannel{self_ch}, ivec2({C}), 0); return; }}"
            f"   // st_noskip: {why}, a held refresh keeps the last render (iChannel{self_ch} = this buffer); {rows}\n")
    p['code'] = div_def(div_fast, div_slow) + code[:at] + hold + code[at:]

def self_channel(p):
    outs = {o['id'] for o in p.get('outputs', [])}
    for i in p.get('inputs', []):
        if i.get('type') == 'buffer' and i.get('id') in outs: return i['channel']
    return None

def apply(J, gate='auto', image_to_d=True, scale=1.0, bands=2, maxw=0, div_fast=3, div_slow=2, recon=False, no_stars=False, log=print):
    """Rewrites J in place; returns the list of notes it printed. Raises ValueError when a step cannot apply."""
    notes = []
    def say(s): notes.append(s); log(s)
    rp = J['renderpass']
    by = {p['name']: p for p in rp}
    if recon and not (image_to_d and scale < 1.0): raise ValueError('--reconstruct needs --image-to-d S with S < 1')
    if bands > 1 and not image_to_d: raise ValueError('--bands needs --image-to-d')
    # ── 1. VIZ_RENDER_MAX_W ──
    if maxw:
        n = 0
        for p in rp:
            p['code'], k = re.subn(r'#define\s+VIZ_RENDER_MAX_W\s+[0-9.e+]+', f'#define VIZ_RENDER_MAX_W {float(maxw):.1f}', p['code'])
            n += k
        if n: say(f"VIZ_RENDER_MAX_W = {maxw} in {n} place(s)")
    # ── 2. the Image -> Buffer D ──
    dpass = None
    if image_to_d:
        if 'Buffer D' in by: raise ValueError('Buffer D is taken: the Image cannot move there')
        img = by['Image']
        ins = [dict(i) for i in img.get('inputs', [])]
        used = {int(m) for m in re.findall(r'iChannel([0-3])', strip_comments(img['code']))}
        free = [c for c in range(4) if c not in {i['channel'] for i in ins}]
        if not free:
            drop = [i for i in ins if i['channel'] not in used]
            if not drop: raise ValueError('the Image uses all four channels: no room for the hold')
            ins.remove(drop[0]); free = [drop[0]['channel']]
            say(f"Image channel {drop[0]['channel']} ({drop[0].get('type')} {drop[0].get('id')}) is never read by the code: dropped to make room")
        ch = free[0]
        ins.append(bufin(D_ID, ch))
        d = {"outputs": [{"id": D_ID, "channel": 0}], "inputs": sorted(ins, key=lambda i: i['channel']), "code": img['code'],
             "name": "Buffer D", "description": "", "type": "buffer"}
        gate_pass(d, ch, div_fast, div_slow, 0, bands)
        if no_stars and 'return c*c*.8;}' in d['code']:
            d['code'] = d['code'].replace('return c*c*.8;}', 'return vec3(0.);}', 1); say('stars removed')
        elif scale < 1.0 and 'float res=iResolution.x*1.;' in d['code']:
            d['code'] = d['code'].replace('float res=iResolution.x*1.;', f'float res=iResolution.x*{scale}*0.8;', 1); say(f'stars: cells sized to the {scale} render')
        if scale < 1.0:
            O, C, at = entry(d['code'])
            hold_end = d['code'].index('\n', d['code'].index('st_noskip:', at)) + 1
            jit = (f"    {{ int ph = (iFrame / SR_DIV) & 3; {C} += vec2(ph == 0 || ph == 2 ? -0.25 : 0.25, ph < 2 ? -0.25 : 0.25); }}   // st_noskip --reconstruct: a quarter-pixel jitter, 4 phases\n" if recon else "")
            d['code'] = (d['code'][:hold_end] +
                         f"    if ({C}.x > iResolution.x * {scale} + 1.0 || {C}.y > iResolution.y * {scale} + 1.0) {{ {O} = vec4(0.0); return; }}   // st_noskip: the picture is drawn at {scale} of the canvas (the Image upsamples it)\n"
                         + jit + f"    {C} /= {scale};\n" + d['code'][hold_end:])
        scale_img = scale
        if recon:
            if 'Buffer C' in by: raise ValueError('--reconstruct needs Buffer C free')
            d['name'] = 'Buffer C'; d['outputs'] = [{"id": C_ID, "channel": 0}]
            for i in d['inputs']:
                if i.get('id') == D_ID: i['id'] = C_ID; i['filepath'] = "/media/previz/buffer02.png"
            acc = {"outputs": [{"id": D_ID, "channel": 0}], "inputs": [bufin(C_ID, 0), bufin(D_ID, 1)],
                   "code": div_def(div_fast, div_slow) + f"""// st_noskip --reconstruct: Buffer C draws the picture at {scale} of the canvas, shifted by a quarter pixel in a 4-phase pattern; this
// buffer accumulates it at FULL resolution: a Gaussian kernel over the four phases, a TAA clamp against the new render's neighbourhood,
// smooth areas follow the plain upsample (no history), detailed ones converge on the four sub-pixel samples.
void mainImage(out vec4 O, in vec2 P) {{
    vec4 prev = texelFetch(iChannel1, ivec2(P), 0);
    if (iFrame > 1 && (iFrame % SR_DIV) != 0) {{ O = prev; return; }}
    int ph = (iFrame / SR_DIV) & 3;
    vec2 j = vec2(ph == 0 || ph == 2 ? -0.25 : 0.25, ph < 2 ? -0.25 : 0.25);
    vec2 lim = floor(iResolution.xy * {scale}) - 2.0;
    ivec2 q = ivec2(clamp(floor(P * {scale} - j), vec2(1.0), lim));
    vec2 d = (vec2(q) + 0.5 + j) / {scale} - P;
    float w = exp(-dot(d, d) / (2.0 * 0.7 * 0.7));
    vec3 v = texelFetch(iChannel0, q, 0).rgb, mn = v, mx = v;
    for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) {{ vec3 c = texelFetch(iChannel0, q + ivec2(x, y), 0).rgb; mn = min(mn, c); mx = max(mx, c); }}
    vec3 hist = clamp(prev.rgb, mn, mx);
    float rng = dot(mx - mn, vec3(0.299, 0.587, 0.114));
    float k = smoothstep(0.03, 0.15, rng);
    vec2 qf = clamp(P * {scale} - j, vec2(0.5), lim + 0.5);
    vec3 bil = texture(iChannel0, (qf + 0.5) / iResolution.xy).rgb;
    float S = prev.a * 0.85 * k, W = S + w;
    O = vec4(mix(bil, (hist * S + v * w) / max(W, 1e-5), k), min(W, 8.0));
}}
""", "name": "Buffer D", "description": "", "type": "buffer"}
            rp.insert(rp.index(img) + 1, acc); by['Buffer D'] = acc
            scale_img = 1.0
        if scale_img < 1.0:
            img_code = (f"// st_noskip: the picture is rendered in Buffer D at {scale} of the canvas: one bilinear tap up\n"
                        f"void mainImage(out vec4 O, in vec2 C) {{\n    vec2 uv = C / iResolution.xy * {scale};\n"
                        f"    O = vec4(texture(iChannel0, min(uv, vec2({scale}) - 0.75 / iResolution.xy)).rgb, 1.0);\n}}\n")
        else:
            img_code = ("// st_noskip: the picture is rendered in Buffer D (on every SR_DIV-th refresh); this pass only shows it\n"
                        "void mainImage(out vec4 O, in vec2 C) {\n    O = vec4(texelFetch(iChannel0, ivec2(C), 0).rgb, 1.0);\n}\n")
        img['code'] = img_code
        img['inputs'] = [bufin(D_ID, 0)]
        rp.insert(rp.index(img) + 1, d); by[d['name']] = d
        dpass = d
        say(f"Image -> {d['name']} (hold on iChannel{ch}, scale {scale}{f', {bands} bands on {bands} refreshes' if bands > 1 else ''}){' + Buffer D reconstruction' if recon else ''}; Image = {'upsample' if scale_img < 1.0 else 'copy'}")
    # ── 3. the gated buffers ──
    if gate == 'auto':
        gate = [p['name'] for p in rp if p['type'] == 'buffer' and p is not dpass and p['name'] not in ('Buffer A', 'Buffer D')
                and self_channel(p) is not None and (not recon or p['name'] != 'Buffer C')]
    for name in gate:
        p = by.get(name)
        if not p: raise ValueError(f'no pass {name!r}')
        ch = self_channel(p)
        if ch is None: raise ValueError(f'{name} does not read itself: nothing to hold the frame in')
        gate_pass(p, ch, div_fast, div_slow, bands if (image_to_d and bands > 1) else 0)
        say(f"{name}: gated (hold on iChannel{ch}" + (f", on refresh phase {bands} after Buffer D's {bands} bands" if image_to_d and bands > 1 else "") + ")")
    # ── 4. the envelope: the Image first, a fresh id ──
    order = {'image': 0, 'common': 1, 'buffer': 2, 'sound': 3}
    rp.sort(key=lambda p: (order.get(p['type'], 9), p['name']))
    J.setdefault('flags', {})['mFlagMultipass'] = True
    try:
        from st_header import fresh as _fresh
    except ImportError:
        import os as _os; sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); from st_header import fresh as _fresh
    _fresh(J)                                   # the new-shader header (st_header.py): id -1, usePreview 0, ... = it SAVES on shadertoy.com
    return notes

def _arg(name, default=None):
    if name not in sys.argv: return default
    i = sys.argv.index(name)
    return sys.argv[i + 1] if i + 1 < len(sys.argv) and not sys.argv[i + 1].startswith('--') else default

if __name__ == '__main__':
    src, dst = sys.argv[1], sys.argv[2]
    g = _arg('--gate', '')
    gate = 'auto' if g == 'auto' else [s.strip() for s in (g or '').split(',') if s.strip()]
    J = json.load(open(src, encoding='utf-8'))
    try:
        apply(J, gate=gate, image_to_d='--image-to-d' in sys.argv, scale=float(_arg('--image-to-d', '1') or '1'),
              bands=int(_arg('--bands', '1') or '1'), maxw=int(_arg('--maxw', '0') or '0'),
              div_fast=int(_arg('--div-fast', '3')), div_slow=int(_arg('--div-slow', '2')),
              recon='--reconstruct' in sys.argv, no_stars='--no-stars' in sys.argv)
    except ValueError as e:
        raise SystemExit(str(e))
    print('info.id = -1 (a new shader; the original keeps its id)')
    json.dump(J, open(dst, 'w', encoding='utf-8'), ensure_ascii=False)
    print('wrote', dst, [(p['name'], len(p['code'])) for p in J['renderpass']])
