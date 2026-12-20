#!/usr/bin/env python3
"""viz_import.py -- Surrealizer / Surrealizer SDK multi-pass visualizers as mod2glsl vizzes (2026-12-14).

   37  Twister             --twister    the SDK demo's viz #10 (visualizers/twister.json = the SDK's hyperspace_wormhole.json):
                                        Buffer A (flight + beat state) + Image
   38  Nullpunkt           --nullpunkt  the SDK demo's viz #15 (visualizers/nullpunkt.json; PCrush, shadertoy.com/view/7fjcWc):
                                        Buffer A (scene) + Buffer B (clock, music) + Image (font overlay) + Common
   39  Melee Island Tours  --melee      Surrealizer web viz 43 / app program45 (visualizers/melee_island_tours.json): the
                                        Gaussian-splat Melee Island with THE JET; Buffer A (splat projection) + Buffer B
                                        (composite) + Image, the splats packed in textures/monkey_gs.png
   40  Crystal             --crystal    kilja's sflfDN (visualizers/crystal.json, the user's file of 2026-12-17): Buffer A (a
                                        bloom of refracting crystal prisms) + Image (looping-noise refraction over it); no
                                        music input in the source

How a source lands in the player (mod2glsl owns Buffer A = song engine + DFT, and the Image = the GUI drawn over _VizScene):
  * source Buffer A -> player Buffer B (XsXGR8), source Buffer B -> player Buffer C (4sXGR8). The render order stays the
    same, so every pass reads its inputs from the same frame as in the source (this frame / last frame).
  * the source Image becomes _VizScene() inside the player Image. Its channels move to the Image's free ones: ch0 (font
    atlas) and ch1 (Buffer A) are the player's own, ch2 / ch3 carry the viz's buffers or texture.
  * EVERY identifier of the source is renamed with the viz prefix (_v37...), locals included, so no player #define or
    function can collide with it. Struct fields are renamed together with their .accesses; swizzles never.
  * the host's music texture (Surrealizer's 512x2 "mic": row 0 spectrum, row 1 waveform) is rebuilt from Buffer A by
    the viz 34 shim; the host's beat rig (iBPM, iBeatNum, iBeatDet, iBeatNrg, ...) is synthesised from the module tempo.
  * comments are stripped (the page carries the code once per pass); the full sources ship in visualizers/.

build(viznum) -> dict(title, passes=[player Buffer B, (Buffer C)], scene=GLSL for the Image, image_inputs={2: .., 3: ..},
                      report=dict(...)).  `python3 viz_import.py [37 38 39 40]` prints the reports.
"""
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
VIZ_DIR = os.path.join(HERE, 'visualizers')

_MELEE_ZOOM = ('float r = GS_ORBIT_R * clamp(iScale, 0.35, 3.0);',   # viz 39's camera: the page's zoom, > 1 = closer (2026-12-16)
               'float r = GS_ORBIT_R * clamp(iScale > 0.001 ? 1.0 / iScale : 1.0, 0.35, 3.0);')
VIZZES = {
    37: dict(title='Twister', file='twister.json',
             bufs={'Buffer A': 'B'}, image_ch={0: 3, 1: 1}, defines={}),
    38: dict(title='Nullpunkt', file='nullpunkt.json',
             bufs={'Buffer A': 'B', 'Buffer B': 'C'}, image_ch={0: 3, 1: 2, 2: 0},
             # "set this to the song's tempo": the camera cuts every SHOT_BEATS beats follow the module's own BPM
             defines={'BPM': 'float(BPM)'}),
    39: dict(title='Melee Island Tours', file='melee_island_tours.json',
             bufs={'Buffer A': 'B', 'Buffer B': 'C'}, image_ch={0: 2, 1: 3},
             # user 2026-12-14: "remove shakin of mountain but keep ligthning": each strike's ground quake (island,
             # fire seat, monkeys' feet, bolt anchor) off; the bolts, the deck flash and the cloud flare stay
             # user 2026-12-16: "dont flash fire to the beat like lightning , it has to flash a little but to noise": the
             # flame's kick leap (x1.6) -> a two-octave simplex flicker (about +-12 % slow, +-5 % fast) and the frame's
             # beat exposure pulse ("the fire carries the beat") off; the lightning keeps the beat
             defines={'GS_QUAKE_AMP': '0.0', 'GS_BEAT_GAIN': '0.0'},
             # user 2026-12-16: "can you add shift + mouse movement up down to zoom in/out", "zoom = get closer w/ camera in z":
             # the orbit radius takes the page's zoom (iScale as a uniform; 1 = as before, > 1 = closer, 0 on shadertoy.com =
             # as before); the source's own iScale (the app's zoom pill) was > 1 = farther, and the page held it at 1.0
             host_uniforms=('iScale',),
             subs={'Image': [_MELEE_ZOOM], 'Buffer A': [_MELEE_ZOOM],
                   'Buffer B': [_MELEE_ZOOM,
                                ('fl_uASc = 1.0 + 0.6 * clamp(iBeatDet * 3.0, 0.0, 1.0) * gKicksPresent;',
                                 'fl_uASc = 1.0 + 0.12 * fl_snoise(vec3(iTime * 2.3, 11.7, 3.1)) + 0.05 * fl_snoise(vec3(iTime * 9.1, 5.3, 17.9));')]}),
    # user 2026-12-17: "add this as visualizer for MOD2GLSL called Crystal" (~/Downloads/sflfDN.json, made for Kdenlive's Shadert0y
    # plugin). The plugin's slider uniforms iParams0..4 read 0 on a page: as 0.0 constants they give the shader's own fallbacks
    # (refraction, intensity 0.5, noise scale 2.5, 4 s loop, radius 0.6). hold_self: the scene buffer gets a self-input on ch0
    # (its code never reads it) so the no-skip json holds it between renders.
    40: dict(title='Crystal', file='crystal.json',
             bufs={'Buffer A': 'B'}, image_ch={0: 3}, defines={}, hold_self={'Buffer A': 0},
             subs={'Image': [('uniform float iParams%d;' % _k, 'const float iParams%d = 0.0;' % _k) for _k in range(5)]}),
}

PLAYER_BUF = {'A': '4dXGR8', 'B': 'XsXGR8', 'C': '4sXGR8', 'D': 'XdfGR8'}
PLAYER_BUF_FILE = {'A': 'buffer00', 'B': 'buffer01', 'C': 'buffer02', 'D': 'buffer03'}
SMP_BUF = {"filter": "linear", "wrap": "clamp", "vflip": "true", "srgb": "false", "internal": "byte"}
FONT_PATH = "/media/a/08b42b43ae9d3c0605da11d0eac86618ea888e62cdd9518ee8b9097488b31560.png"   # ShaderToy font = tex21
TEX_PATHS = {'tex21.png': FONT_PATH}            # the SDK's local names of ShaderToy media
MUSIC_TYPES = ('music', 'mic', 'musicstream', 'soundcloud')

# ── what is never renamed: GLSL ES 3.00 keywords, types, built-ins, preprocessor words, ShaderToy's uniforms ──────────
KEEP = set("""
attribute const uniform varying buffer shared layout location centroid flat smooth invariant precise break continue do
for while switch case default if else in out inout float int uint void bool true false discard return struct precision
lowp mediump highp mat2 mat3 mat4 mat2x2 mat2x3 mat2x4 mat3x2 mat3x3 mat3x4 mat4x2 mat4x3 mat4x4 vec2 vec3 vec4 ivec2 ivec3
ivec4 uvec2 uvec3 uvec4 bvec2 bvec3 bvec4 sampler2D sampler3D samplerCube sampler2DShadow samplerCubeShadow sampler2DArray
sampler2DArrayShadow isampler2D isampler3D isamplerCube isampler2DArray usampler2D usampler3D usamplerCube usampler2DArray
radians degrees sin cos tan asin acos atan sinh cosh tanh asinh acosh atanh pow exp log exp2 log2 sqrt inversesqrt abs sign
floor trunc round roundEven ceil fract mod modf min max clamp mix step smoothstep isnan isinf floatBitsToInt floatBitsToUint
intBitsToFloat uintBitsToFloat packSnorm2x16 unpackSnorm2x16 packUnorm2x16 unpackUnorm2x16 packHalf2x16 unpackHalf2x16
length distance dot cross normalize faceforward reflect refract matrixCompMult outerProduct transpose determinant inverse
lessThan lessThanEqual greaterThan greaterThanEqual equal notEqual any all not textureSize texture textureProj textureLod
textureOffset texelFetch texelFetchOffset textureProjOffset textureLodOffset textureProjLod textureProjLodOffset textureGrad
textureGradOffset textureProjGrad textureProjGradOffset dFdx dFdy fwidth
define undef ifdef ifndef elif endif error pragma extension version line defined enable require warn disable
__LINE__ __FILE__ __VERSION__ GL_ES HW_PERFORMANCE
iResolution iTime iTimeDelta iFrame iFrameRate iChannelTime iChannelResolution iMouse iDate iSampleRate
iChannel0 iChannel1 iChannel2 iChannel3 fragColor fragCoord
""".split())

# The host's uniforms the sources read, as mod2glsl synthesises them (only the ones a pass uses are emitted).
HOST = {
    'iBPM':          '#define iBPM          float(BPM)',
    'iBeat':         '#define iBeat         (iTime * float(BPM) / 60.0)',
    'iBeatNum':      '#define iBeatNum      floor(iTime * float(BPM) / 60.0)',
    'iBeatPhase':    '#define iBeatPhase    fract(iTime * float(BPM) / 60.0)',
    'iBeatDet':      '#define iBeatDet      {p}beatDet()',
    'iBeatNrg':      '#define iBeatNrg      {p}bass()',
    'iBeatAvg':      '#define iBeatAvg      {p}bass()',
    'iBeatPresent':  '#define iBeatPresent  1.0',
    'gBeatPresent':  '#define gBeatPresent  1.0',
    'gKicksPresent': '#define gKicksPresent 1.0',
    'gBPMStable':    '#define gBPMStable    1.0',
    'iScale':        '#define iScale        1.0',
    'iVREyeSep':     '#define iVREyeSep     0.0',
    'ifFragCoordOffsetUniform': '#define ifFragCoordOffsetUniform vec2(0.0)',   # the app's tile offset for hq renders; 0 live
}
HOST_UNIFORM = {   # a host name a viz takes from the player page as a uniform instead of the constant above (cfg 'host_uniforms')
    'iScale':        'uniform float iScale;',
}
NEEDS_MIC = ('iBeatNrg', 'iBeatAvg')

_ID = re.compile(r'(?<![\w])[A-Za-z_]\w*')
_SWZ = re.compile(r'[xyzw]{1,4}|[rgba]{1,4}|[stpq]{1,4}')
_DECL_TYPES = r'(?:float|int|uint|bool|[iub]?vec[234]|mat[234](?:x[234])?|sampler2D|sampler3D|samplerCube)'


def strip_comments(code):
    """Comments out, line structure kept (a // comment ends at its newline, a /* */ keeps its newlines)."""
    out, i, n = [], 0, len(code)
    while i < n:
        if code.startswith('//', i):
            j = code.find('\n', i)
            i = n if j < 0 else j
        elif code.startswith('/*', i):
            j = code.find('*/', i + 2)
            j = n if j < 0 else j + 2
            out.append('\n' * code.count('\n', i, j) or ' ')
            i = j
        else:
            out.append(code[i])
            i += 1
    text = ''.join(out)
    text = re.sub(r'[ \t]+\n', '\n', text)
    return re.sub(r'\n{3,}', '\n\n', text)


def struct_spans(code):
    """(body start, body end, name) of every struct declaration."""
    spans = []
    for m in re.finditer(r'\bstruct\s+([A-Za-z_]\w*)\s*\{', code):
        depth, i = 1, m.end()
        while depth and i < len(code):
            depth += {'{': 1, '}': -1}.get(code[i], 0)
            i += 1
        spans.append((m.end(), i - 1, m.group(1)))
    return spans


def struct_fields(code, spans):
    fields = set()
    for a, b, _ in spans:
        for stmt in code[a:b].split(';'):
            toks = [t for t in re.findall(r'[A-Za-z_]\w*|\[[^\]]*\]', stmt) if t not in ('highp', 'mediump', 'lowp', 'const')]
            for t in toks[1:]:
                if not t.startswith('[') and not _SWZ.fullmatch(t):
                    fields.add(t)
    return fields


def declares(code, name):
    """The source declares `name` itself (a variable of a built-in type, or a #define)."""
    return re.search(r'(?:\b' + _DECL_TYPES + r'\s+|#\s*define\s+)' + re.escape(name) + r'\b', code) is not None


def rename_all(code, prefix, keep):
    """Every identifier not in `keep` -> prefix + name. Not touched: swizzles / .members other than the source's own
    struct fields, the directive word after '#', swizzle-like field names inside struct bodies, number suffixes."""
    spans = struct_spans(code)
    fields = struct_fields(code, spans)
    directive_at = {m.start(1) for m in re.finditer(r'^[ \t]*#[ \t]*([A-Za-z_]\w*)', code, re.M)}
    out, last, renamed = [], 0, set()
    for m in _ID.finditer(code):
        s, t = m.start(), m.group(0)
        if s in directive_at or t in keep or t.startswith(('gl_', 'GL_')):
            continue
        if s and code[s - 1] == '.':
            if t not in fields:
                continue
        elif _SWZ.fullmatch(t) and any(a <= s < b for a, b, _ in spans):
            continue
        out.append(code[last:s])
        out.append(prefix + t)
        last = m.end()
        renamed.add(t)
    out.append(code[last:])
    return ''.join(out), renamed


def mic_shim(p, ch):
    """Surrealizer's 512x2 music texture rebuilt from player Buffer A on iChannel<ch> (the viz 34 shim): row 0 =
    DynamicFFT-style weighted spectrum in dB (window -67..-23 dBFS, pow 1.5), row 1 = the waveform (0.5-centred)."""
    c = 'iChannel%d' % ch
    return f"""#ifndef {p}MICDB
#define {p}MICDB 8.5   // level trim: mod2glsl's raw mix is ~20 dB under Surrealizer's maximised master
#endif
float {p}micHz(float x){{ float w = clamp(x, 0.0, 1.0) * 4663.2; if (w < 48.0) return 20.0 + w / 0.6; if (w < 948.0) return 100.0 + (w - 48.0); return 1000.0 + (w - 948.0) / 1.2; }}
vec4 {p}mic(vec2 uv){{
    uv = clamp(uv, 0.0, 1.0);
    if (uv.y < 0.5) {{
        float b = {p}micHz(uv.x) / 16.0; int i0 = int(b); float fr = b - float(i0);
        float m0 = texelFetch({c}, ivec2(min(i0, 255), 1), 0).r, m1 = texelFetch({c}, ivec2(min(i0 + 1, 255), 1), 0).r;
        float mag = mix(m0, m1, fr) * VIZ_SPECTRUM_GAIN;
        float dB = 20.0 * log2(max(mag, 1e-6)) * 0.30103 + {p}MICDB;
        return vec4(pow(clamp((dB + 67.0) / 44.0, 0.0, 1.0), 1.5));
    }}
    int off = max(0, int(iResolution.x) - 512);
    float a = texelFetch({c}, ivec2(off + int(uv.x * 511.0), 70), 0).a;
    return vec4(clamp(0.5 + (a - 0.5) * 1.25, 0.0, 1.0));
}}
vec4 {p}mic(vec2 uv, float lod){{ return {p}mic(uv); }}
vec4 {p}mic(ivec2 q, int lod){{ return {p}mic((vec2(q) + 0.5) / vec2(512.0, 2.0)); }}
float {p}bass(){{ float s = 0.0; for (int i = 1; i <= 7; i++) s += {p}mic(vec2((float(i) + 0.5) / 512.0, 0.25)).r; return s / 7.0; }}
"""


def rig(p, used, mic_ch, unis=()):
    lines = ["#ifndef VIZ_SPECTRUM_GAIN", "#define VIZ_SPECTRUM_GAIN 1.0", "#endif",
             "#ifndef BPM", "#define BPM 125.0", "#endif"]
    text = '\n'.join(lines) + '\n'
    if mic_ch is not None:
        text += mic_shim(p, mic_ch)
    if 'iBeatDet' in used:
        text += (f"float {p}beatDet(){{ float ph = fract(iTime * float(BPM) / 60.0); "
                 f"return clamp(smoothstep(0.0, 0.06, ph) * exp(-ph * 5.0) * 1.15, 0.0, 1.0); }}\n")
    for name in sorted(used):
        text += (HOST_UNIFORM[name] if name in unis else HOST[name].format(p=p)) + '\n'
    return text


def _sampler(s):
    out = dict(SMP_BUF)
    for k in ('filter', 'wrap', 'vflip', 'srgb', 'internal'):
        if isinstance(s, dict) and k in s:
            out[k] = str(s[k])
    return out


def tex_path(inp):
    """The player's path of a texture input: ShaderToy media as they are, the SDK's local names mapped (tex21.png = the
    font), anything else as /media/a/<name>, which the page embeds from textures/<name>."""
    fp = str(inp.get('filepath') or '')
    if fp.startswith('/media/'):
        return fp
    name = os.path.basename(str(inp.get('src') or fp))
    return TEX_PATHS.get(name, '/media/a/' + name)


def _load(path):
    d = json.load(open(path, encoding='utf-8'))
    d = d[0] if isinstance(d, list) else d
    return d.get('Shader', d)


def build(viznum, viz_dir=None):
    cfg = VIZZES[viznum]
    p = '_v%d' % viznum
    src = _load(os.path.join(viz_dir or VIZ_DIR, cfg['file']))
    passes = {rp['name']: rp for rp in src['renderpass']}
    common = ''.join(rp.get('code', '') for rp in src['renderpass'] if rp.get('type') == 'common')
    # source buffer output id -> player buffer letter
    out_letter = {}
    for name, letter in cfg['bufs'].items():
        for o in passes[name].get('outputs', []):
            out_letter[str(o.get('id'))] = letter
    report = dict(title=cfg['title'], renamed=0, host={}, unresolved={}, music={}, notes=[])

    def player_input(inp, ch):
        ty = inp.get('type') or inp.get('ctype')
        if ty == 'texture' and re.fullmatch(r'/media/previz/buffer0[0-3]\.png', str(inp.get('filepath') or '')):
            ty = 'buffer'   # a buffer exported as a "texture" (viz 40's source reads its Buffer A this way)
        if ty == 'buffer':
            letter = out_letter.get(str(inp.get('id')))
            if letter is None:
                m = re.search(r'buffer0(\d)', str(inp.get('filepath') or inp.get('src') or ''))
                letter = 'ABCD'[int(m.group(1))] if m else None
                letter = cfg['bufs'].get('Buffer ' + letter) if letter else None
            if letter is None:
                raise ValueError('%s: buffer input %r maps to no player buffer' % (cfg['file'], inp.get('id')))
            return {"channel": ch, "id": PLAYER_BUF[letter], "filepath": "/media/previz/%s.png" % PLAYER_BUF_FILE[letter],
                    "type": "buffer", "sampler": _sampler(inp.get('sampler'))}
        if ty == 'texture':
            path = tex_path(inp)
            tid = 'vi%d%s' % (viznum, re.sub(r'\W', '', os.path.splitext(os.path.basename(path))[0])[:6])
            return {"channel": ch, "id": tid, "filepath": path, "type": "texture", "sampler": _sampler(inp.get('sampler'))}
        raise ValueError('%s: input type %r is not supported' % (cfg['file'], ty))

    def transform(name, code, music_chs, keep_main):
        """rename, music calls -> mic shim; returns (code, used host names)."""
        text = strip_comments(common + '\n' + code)
        for old, new in cfg.get('subs', {}).get(name, []):   # per-pass code fixes in the source's names, before the renaming
            if text.count(old) != 1:
                raise ValueError('%s %s: a code fix matches %d times, wants 1: %r' % (cfg['file'], name, text.count(old), old[:70]))
            text = text.replace(old, new)
        host_used = {h for h in HOST if re.search(r'\b%s\b' % h, text) and not declares(text, h)}
        keep = KEEP | host_used | ({'mainImage'} if keep_main else set())
        text, renamed = rename_all(text, p, keep)
        report['renamed'] += len(renamed)
        for k, v in cfg['defines'].items():
            text, n = re.subn(r'(#[ \t]*define[ \t]+%s%s\b)[ \t]+[^\n]*' % (re.escape(p), re.escape(k)), r'\1 ' + v, text)
            if not n:
                report['notes'].append('%s: #define %s not found' % (name, k))
        for ch in music_chs:
            c = 'iChannel%d' % ch
            text = re.sub(r'\btextureSize\s*\(\s*%s\s*,\s*0\s*\)' % c, 'ivec2(512, 2)', text)
            text = re.sub(r'\b(?:texture|textureLod|texelFetch)\s*\(\s*%s\s*,' % c, p + 'mic(', text)
            if re.search(r'\b%s\b' % c, text):
                report['notes'].append('%s: the music channel %s is still read some other way' % (name, c))
        leftover = sorted(set(re.findall(r'(?<![\w.])((?:[iug]|if)[A-Z]\w*)', text)) - KEEP - host_used)
        if leftover:
            report['unresolved'][name] = leftover
        return text, host_used

    out_passes = []
    for name in sorted(cfg['bufs']):
        sp = passes[name]
        letter = cfg['bufs'][name]
        inputs, music = [], []
        for inp in sp.get('inputs', []):
            ch = int(inp.get('channel', 0))
            ty = inp.get('type') or inp.get('ctype')
            if ty in MUSIC_TYPES:
                music.append(ch)
                inputs.append({"channel": ch, "id": PLAYER_BUF['A'], "filepath": "/media/previz/buffer00.png",
                               "type": "buffer", "sampler": dict(SMP_BUF)})
            else:
                inputs.append(player_input(inp, ch))
        code, used = transform(name, sp.get('code', ''), music, keep_main=True)
        mic_ch = music[0] if music else None
        if mic_ch is None and any(h in used for h in NEEDS_MIC):
            free = [c for c in (3, 2, 1, 0) if c not in {i['channel'] for i in inputs}]
            if not free:
                raise ValueError('%s %s: no free channel for the music' % (cfg['file'], name))
            mic_ch = free[0]
            inputs.append({"channel": mic_ch, "id": PLAYER_BUF['A'], "filepath": "/media/previz/buffer00.png",
                           "type": "buffer", "sampler": dict(SMP_BUF)})
        hold = cfg.get('hold_self', {}).get(name)
        if hold is not None:   # a self-input for the no-skip hold (st_noskip gates only buffers that read themselves)
            if hold in {i['channel'] for i in inputs}:
                raise ValueError('%s %s: hold_self channel %d is taken' % (cfg['file'], name, hold))
            inputs.append({"channel": hold, "id": PLAYER_BUF[letter], "filepath": "/media/previz/%s.png" % PLAYER_BUF_FILE[letter],
                           "type": "buffer", "sampler": dict(SMP_BUF)})
        report['host']['Buffer ' + letter] = sorted(used)
        report['music']['Buffer ' + letter] = mic_ch
        head = ("// %s -- source %s, mod2glsl viz %d player Buffer %s (viz_import.py; identifiers renamed %s...)\n"
                "#undef fetchPixel\nint fetchPixel(int pi){ return 0; }\n" % (cfg['title'], name, viznum, letter, p))
        out_passes.append({"outputs": [{"channel": 0, "id": PLAYER_BUF[letter]}],
                           "inputs": sorted(inputs, key=lambda i: i['channel']),
                           "code": head + rig(p, used, mic_ch, cfg.get('host_uniforms', ())) + code,
                           "name": "Buffer " + letter, "description": "", "type": "buffer"})

    # ── the Image -> _VizScene ──
    sp = passes['Image']
    cmap = cfg['image_ch']
    music, image_inputs = [], {}
    for inp in sp.get('inputs', []):
        ch = int(inp.get('channel', 0))
        ty = inp.get('type') or inp.get('ctype')
        if ty in MUSIC_TYPES:
            music.append(ch)
            if cmap.get(ch) != 1:
                raise ValueError('%s Image: the music must map to the player Image ch1' % cfg['file'])
            continue
        if ch not in cmap:
            raise ValueError('%s Image: no player channel for its ch%d' % (cfg['file'], ch))
        pc = cmap[ch]
        if ty == 'texture' and tex_path(inp) == FONT_PATH:
            if pc != 0:
                raise ValueError('%s Image: the font must go on ch0' % cfg['file'])
            continue                                         # the player's own ch0 font atlas
        if pc in (0, 1):
            raise ValueError('%s Image: ch%d is the player\'s own' % (cfg['file'], pc))
        image_inputs[pc] = player_input(inp, pc)
    code, used = transform('Image', sp.get('code', ''), music, keep_main=False)
    # the source's channels -> the player Image's (placeholders first: the moves can cross)
    for sc in cmap:
        code = re.sub(r'\biChannel%d\b' % sc, '@@CH%d@@' % sc, code)
        code = re.sub(r'\biChannelResolution\s*\[\s*%d\s*\]' % sc, '@@CR%d@@' % sc, code)
    for sc, pc in cmap.items():
        code = code.replace('@@CH%d@@' % sc, 'iChannel%d' % pc).replace('@@CR%d@@' % sc, 'iChannelResolution[%d]' % pc)
    mic_ch = 1 if (music or any(h in used for h in NEEDS_MIC)) else None
    report['host']['Image'] = sorted(used)
    report['music']['Image'] = mic_ch
    if 'int fetchPixel(' in code:
        raise ValueError('%s Image: carries "int fetchPixel(" (would switch off the player\'s pattern helpers)' % cfg['file'])
    scene = ("// === VIZ %d: %s -- the source Image as _VizScene (viz_import.py; identifiers renamed %s...)\n" % (viznum, cfg['title'], p)
             + rig(p, used, mic_ch, cfg.get('host_uniforms', ())) + code
             + "\nvec3 _VizScene(vec2 C){ vec4 o = vec4(0.0); %smainImage(o, C); return o.rgb; }\n" % p)
    return dict(title=cfg['title'], passes=out_passes, scene=scene, image_inputs=image_inputs, report=report)


if __name__ == '__main__':
    import sys
    for v in [int(a) for a in sys.argv[1:]] or sorted(VIZZES):
        r = build(v)
        rep = r['report']
        print('viz %d %s: %d identifiers renamed; passes %s; scene %d chars; image inputs %s'
              % (v, r['title'], rep['renamed'], [(q['name'], len(q['code']), [(i['channel'], i['id']) for i in q['inputs']]) for q in r['passes']],
                 len(r['scene']), {c: (i['id'], i['filepath'][:40]) for c, i in r['image_inputs'].items()}))
        print('   host rig: %s' % rep['host'])
        print('   music channel: %s' % rep['music'])
        if rep['unresolved']:
            print('   UNRESOLVED host-looking names: %s' % rep['unresolved'])
        for n in rep['notes']:
            print('   note: ' + n)
