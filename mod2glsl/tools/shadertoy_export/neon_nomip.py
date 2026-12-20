#!/usr/bin/env python3
"""neon_nomip.py IN.json OUT.json — mod2glsl viz 31 "Neon Matrix in Box" without Shadertoy's per-frame mipmaps (2026-11-10).
Buffer C's bloom read Buffer B through `textureLod(..., lod 2..6)` with the "mipmap" sampler, and its own trail through a "mipmap" sampler
too: Shadertoy then runs generateMipmap on TWO canvas-size RGBA32F textures EVERY refresh, work no frame gate can hold back (the user:
"skips like crazy" after gating; clean once this was in). Now Buffer B also writes a small box-averaged pyramid of its previous render
(levels 2..6, stacked in the free strip right of the scene, which VIZ_RENDER_MAX_W leaves empty), Buffer C's bloom reads those levels with
plain bilinear taps, and both samplers become "linear". Run AFTER st_noskip (needs the gated Buffer B wrapper and VIZ_RENDER_MAX_W < the
canvas width). Library use: apply(J) -> True when it applied, False when this is not viz 31."""
import json, sys

B_ANCHOR = "    if (C.x > iResolution.x * rs || C.y > iResolution.y * rs) { O = vec4(0.0); return; }\n    _v31_bufB_inner(O, C / rs);\n"
B_NEW = """    {   // neon_nomip: levels 2..6 of the scene's PREVIOUS render, box-averaged, stacked in the free strip right of the scene (x >= base.x + 2):
        // Buffer C's bloom reads them with plain bilinear taps, so no pass needs Shadertoy's per-refresh float-texture mipmaps
        vec2 base = floor(iResolution.xy * rs);
        float x0 = base.x + 2.0, y0 = 0.0;
        for (int k = 2; k <= 6; k++) {
            float f = exp2(float(k));
            vec2 sz = floor(base / f);
            if (C.x >= x0 && C.x < x0 + sz.x && C.y >= y0 && C.y < y0 + sz.y) {
                vec2 p0 = floor(vec2(C.x - x0, C.y - y0)) * f;                     // this level texel's block in the base
                vec4 acc = vec4(0.0);
                for (float j = 1.0; j < f; j += 2.0) for (float i = 1.0; i < f; i += 2.0)   // a tap on each 2x2 corner = an exact 2x2 mean
                    acc += texture(iChannel0, (p0 + vec2(i, j)) / iResolution.xy);
                O = acc / (f * f * 0.25); return;
            }
            y0 += sz.y + 2.0;
        }
    }
""" + B_ANCHOR
C_ANCHOR = "vec2 _rsC = vec2(1.0);\n"
C_NEW = C_ANCHOR + """vec4 _atlas(vec2 uv, float lod) {   // neon_nomip: level `lod` (2..6) of Buffer B's pyramid (see Buffer B), uv over the scene; defined BEFORE the texture() macro below
    vec2 base = floor(iResolution.xy * _rsC.x);
    float x0 = base.x + 2.0, y0 = 0.0;
    for (int k = 2; k < 7; k++) { if (float(k) >= lod - 0.5) break; y0 += floor(base.y / exp2(float(k))) + 2.0; }
    vec2 sz = floor(base / exp2(lod));
    vec2 t = clamp(uv * sz, vec2(0.5), sz - 0.5);
    return texture(iChannel0, (vec2(x0, y0) + t) / iResolution.xy);
}
"""
C_TAP_OLD = "            bloom = pow(textureLod(iChannel0, sampleCoord, lod).rgb, vec3(2.2))*wg + bloom;"
C_TAP_NEW = "            bloom = pow(_atlas(sampleCoord, lod).rgb, vec3(2.2))*wg + bloom;   // neon_nomip: the pyramid, not a mip level"

def apply(J, log=print):
    by = {p['name']: p for p in J['renderpass']}
    if 'Buffer C' not in by or '_v31makeBloom' not in by['Buffer C']['code'] or 'Buffer B' not in by:
        return False                                              # not viz 31
    b, c = by['Buffer B']['code'], by['Buffer C']['code']
    if b.count(B_ANCHOR) != 1 or c.count(C_ANCHOR) != 1 or c.count(C_TAP_OLD) != 1:
        raise ValueError('neon_nomip: the viz 31 Buffer B / C wrappers do not look as expected (run st_noskip first, VIZ_RENDER_MAX_W set)')
    by['Buffer B']['code'] = b.replace(B_ANCHOR, B_NEW)
    by['Buffer C']['code'] = c.replace(C_ANCHOR, C_NEW).replace(C_TAP_OLD, C_TAP_NEW)
    for i in by['Buffer C']['inputs']:
        if i.get('type') == 'buffer' and i.get('sampler', {}).get('filter') == 'mipmap':
            i['sampler'] = dict(i['sampler'], filter='linear'); log(f"neon_nomip: Buffer C iChannel{i['channel']} ({i['id']}) mipmap -> linear")
    for p in J['renderpass']:
        for i in p.get('inputs', []):
            if i.get('type') == 'buffer' and i.get('sampler', {}).get('filter') == 'mipmap':
                log(f"!! {p['name']} iChannel{i['channel']} still samples a buffer with mipmaps")
    log('neon_nomip: Buffer B writes the bloom pyramid, Buffer C reads it; no per-frame mipmaps')
    return True

if __name__ == '__main__':
    src, dst = sys.argv[1], sys.argv[2]
    J = json.load(open(src, encoding='utf-8'))
    try:
        if not apply(J): print('not viz 31 (no _v31makeBloom in Buffer C): nothing to do')
    except ValueError as e:
        raise SystemExit(str(e))
    json.dump(J, open(dst, 'w', encoding='utf-8'), ensure_ascii=False)
    print('wrote', dst)
