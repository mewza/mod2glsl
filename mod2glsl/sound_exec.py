#!/usr/bin/env python3
"""Ground-truth Sound-tab executor.

Pipeline: ShaderToy (Common+Sound) GLSL --glslangValidator--> SPIR-V
          --spirv-cross --cpp--> C++ --clang--> native exe that RUNS
          mainSound(samp,time) per sample and writes a WAV.

This executes the ACTUAL compiled shader on CPU (no GPU, no guessing),
so timing/effect bugs are observed numerically instead of inferred.

Usage: python3 sound_exec.py <base>  [seconds]
       (reads <base>_common.glsl + <base>_sound.glsl; default base 2ND_PM_v142)
"""
import os, sys, subprocess, struct, wave

ROOT = os.path.dirname(os.path.abspath(__file__))  # the package: the toolchain sits beside this file
TABS = os.environ.get("SE_TABS") or ROOT          # where the .glsl/.png/.wav live
GLSLANG = f"{ROOT}/glslang/src/StandAlone/glslangValidator"
SPIRV_CROSS = f"{ROOT}/spirv-cross/src/spirv-cross"
SC_INC = f"{ROOT}/spirv-cross/src/include"
GLM_INC = f"{ROOT}/glm_lib"
try:                                   # shared render rate (--mixrate 44|48)
    import mixrate as _mixrate
    SAMPLE_RATE = int(os.environ.get('FORCE_SR') or _mixrate.SR())
except Exception:
    SAMPLE_RATE = int(os.environ.get('FORCE_SR') or 44100)
LOCAL_SIZE = 64

base = sys.argv[1] if len(sys.argv) > 1 else "2ND_PM_v142"
seconds = float(sys.argv[2]) if len(sys.argv) > 2 else 12.0

common = open(f"{TABS}/{base}_common.glsl").read()
sound = open(f"{TABS}/{base}_sound.glsl").read()

# ── PNG mode detection ──────────────────────────────────────────────────
# If --png was used, sound (or common) calls texelFetch(iChannel3,...).
# ShaderToy declares iChannel3 automatically; the compute wrapper must too,
# OR we rewrite the fetchPixel call to read from an SSBO-loaded byte buffer.
# Strategy: detect, load the PNG bytes via PIL, and rewrite fetchPixel to
# index a uint[] buffer instead of texelFetching iChannel3. The rest of
# the shader (which only sees fetchPixel) needs no other change.
_uses_ichan3 = "iChannel3" in sound or "iChannel3" in common
_png_path = f"{TABS}/{base.replace('_shadertoy','')}_player_data.png"
_png_buf  = None
if _uses_ichan3 and os.path.exists(_png_path):
    try:
        from PIL import Image as _Image
        _png_buf = _Image.open(_png_path).convert('RGBA').tobytes()
        print(f"PNG-mode build: loaded {_png_path} ({len(_png_buf):,} bytes)")
    except Exception as _e:
        print(f"⚠️ PNG-mode detected but couldn't load PNG: {_e}")

wrapper_head = f"""#version 310 es
precision highp float;
precision highp int;
const float iSampleRate = {float(SAMPLE_RATE)};   // the Sound follows the page's rate (12-18)
layout(local_size_x = {LOCAL_SIZE}) in;
layout(std430, binding = 0) buffer OutBuf {{ vec2 outSamples[]; }};
"""

# If PNG mode: pipe PNG bytes in via a second SSBO. The shader's fetchPixel()
# function (which calls texelFetch on iChannel3) is rewritten below to read
# from the SSBO instead. This lets the native-CPU executor run --png builds
# without needing a real GPU sampler.
if _uses_ichan3:
    wrapper_head += "layout(std430, binding = 1) readonly buffer PngBuf { uint pngBytes[]; };\n"

wrapper_head += "// ===== ShaderToy Common tab (verbatim) =====\n"

# Rewrite fetchPixel in sound (and common, just in case) — replace its
# body with an SSBO byte read. The byte packing matches the original PNG
# format (big-endian RGBA per 4-byte pixel) so getByte/getU32 still work.
def _patch_fetchpixel(src):
    import re as _re
    # Match the WHOLE fetchPixel body including ONE level of nested braces
    # (the PNG_F cache body has an `if(grp!=_pf.gidx){...}` block inside).
    # `[^{}]+` eats non-brace runs; `\{[^{}]*\}` eats a single balanced inner
    # block.  This is enough for the current emitters; deeper nesting would
    # need a real brace counter.
    pat = _re.compile(
        r'int fetchPixel\(int (\w+)\)\s*\{(?:[^{}]+|\{[^{}]*\})*\}',
        _re.S)
    def _repl(m):
        v = m.group(1)
        return (f"int fetchPixel(int {v}) {{\n"
                f"    int base = {v} * 4;\n"
                f"    return (int(pngBytes[base])<<24)|"
                f"(int(pngBytes[base+1])<<16)|"
                f"(int(pngBytes[base+2])<<8)|"
                f"int(pngBytes[base+3]);\n"
                f"}}")
    return pat.sub(_repl, src, count=1)
if _uses_ichan3:
    sound  = _patch_fetchpixel(sound)
    common = _patch_fetchpixel(common)
    # Catch ANY other `texelFetch(iChannel3, ivec2(X,Y), L)` call (e.g.
    # the magic-byte check in mainSound) and rewrite it to read from the
    # SSBO. Returns a vec4 packed exactly the way ShaderToy returns one.
    def _patch_any_ichan3_texelfetch(src):
        import re as _re
        pat = _re.compile(
            r'texelFetch\(\s*iChannel3\s*,\s*ivec2\(([^,]+?),\s*([^)]+?)\)\s*,\s*\d+\s*\)')
        def _repl(m):
            x, y = m.group(1).strip(), m.group(2).strip()
            # pixel index = y*1024 + x; SSBO holds 1 byte per element,
            # 4 bytes per pixel in RGBA order.
            return (f"vec4(float(pngBytes[(({y})*1024+({x}))*4+0])/255.0,"
                    f"float(pngBytes[(({y})*1024+({x}))*4+1])/255.0,"
                    f"float(pngBytes[(({y})*1024+({x}))*4+2])/255.0,"
                    f"float(pngBytes[(({y})*1024+({x}))*4+3])/255.0)")
        return pat.sub(_repl, src)
    sound  = _patch_any_ichan3_texelfetch(sound)
    common = _patch_any_ichan3_texelfetch(common)
    # NEW (--png v1.75): emitter uses `int _fetchPixel(int pi,sampler2D ch,int ro)`
    # plus a per-pass `#define fetchPixel(pi) _fetchPixel(pi,iChannel3,0)`. Rewrite the
    # underscore fn to read the SSBO (ignoring the sampler arg), then neutralise the
    # leftover iChannel3 token so it compiles in the sampler-less compute wrapper.
    def _patch_underscore_fetchpixel(src):
        import re as _re
        pat = _re.compile(
            r'int _fetchPixel\(int (\w+)\s*,\s*sampler2D \w+\s*,\s*int (\w+)\)\s*\{(?:[^{}]+|\{[^{}]*\})*\}',
            _re.S)
        def _repl(m):
            pi, ro = m.group(1), m.group(2)
            return ("int _fetchPixel(int %s,int _ch,int %s) {\n"
                    "    int base = ((%s)*1024+(%s))*4;\n"
                    "    return (int(pngBytes[base])<<24)|(int(pngBytes[base+1])<<16)|(int(pngBytes[base+2])<<8)|int(pngBytes[base+3]);\n"
                    "}" % (pi, ro, ro, pi))
        return pat.sub(_repl, src, count=1)
    sound  = _patch_underscore_fetchpixel(sound)
    common = _patch_underscore_fetchpixel(common)
    sound  = sound.replace("iChannel3", "0")
    common = common.replace("iChannel3", "0")
# SOLO (v1.75): Sound reads Buffer A on iChannel0 for per-channel solo flags
# (row 2 px 16+ch). sound_exec has no Buffer A → treat every solo read as 0 (no
# solo) so the FULL mix renders. Solo is an interactive HTML-player feature, off
# in an offline render. Unconditional (covers png and non-png builds).
import os as _os_solo, re as _re_solo
_solo_pat = _re_solo.compile(r'texelFetch\(\s*iChannel0\s*,\s*ivec2\(([^,]+),[^)]*\)\s*,\s*\d+\s*\)')
_solo_force = _os_solo.environ.get('SOLO_FORCE')   # e.g. "16" → force only ch0 (px16) soloed
if _solo_force is not None:
    _sub = r'vec4(((\1)==%s)?1.0:0.0)' % _solo_force
else:
    _sub = 'vec4(0.0)'
sound  = _solo_pat.sub(_sub, sound)
common = _solo_pat.sub(_sub, common)
wrapper_main = f"""
// ===== compute entrypoint: one invocation == one stereo sample =====
void main() {{
    uint gid = gl_GlobalInvocationID.x;
    int samp = int(gid);
    vec2 s = mainSound(samp, float(samp) / {float(SAMPLE_RATE)});
    outSamples[gid] = s;
}}
"""
comp_src = wrapper_head + common + "\n// ===== ShaderToy Sound tab (verbatim) =====\n" + sound + wrapper_main

# ── glslang-compat transforms (executor .comp ONLY; shipped tabs untouched) ──
# Desktop glslang (Vulkan/ES strict) parses `struct.length` as the array
# `.length()` operator. SampleInfo has a member literally named `length`.
# ANGLE/WebGL2 (ShaderToy) accepts it; glslang doesn't. There are ZERO real
# `arr.length()` calls in this codebase, so a blanket rename is exact and
# preserves identical math.
# Older builds ship `int start, length, loopStart` (raw field name).
# Newer builds (post-smpLen rename) already ship `int start, smpLen, loopStart`.
# Both need the glslang-compat name so we rename the old form here; the new
# form already has smpLen so the replace is a no-op.
if "int start, length, loopStart" in comp_src:
    comp_src = comp_src.replace(
        "int start, length, loopStart",
        "int start, sampLen, loopStart")
    comp_src = comp_src.replace(".length", ".sampLen")
elif "int start, smpLen, loopStart" not in comp_src:
    raise AssertionError("SampleInfo struct not found in source — wrong base?")
comp_path = f"/tmp/{base}_exec.comp"
open(comp_path, "w").write(comp_src)
print(f"assembled {comp_path}: {comp_src.count(chr(10))+1} lines")

spv = f"/tmp/{base}_exec.spv"
r = subprocess.run([GLSLANG, "-V", "--target-env", "vulkan1.0", "-S", "comp",
                    "-o", spv, comp_path], capture_output=True, text=True)
if r.returncode != 0:
    print("=== glslangValidator FAILED ===")
    print(r.stdout[-6000:])
    print(r.stderr[-2000:])
    sys.exit(1)
print(f"glslang OK -> {spv} ({os.path.getsize(spv)} bytes)")

cpp = f"/tmp/{base}_exec.spv.cpp"
r = subprocess.run([SPIRV_CROSS, "--cpp", "--output", cpp, spv],
                   capture_output=True, text=True)
if r.returncode != 0:
    print("=== spirv-cross FAILED ===")
    print(r.stdout[-3000:]); print(r.stderr[-3000:])
    sys.exit(1)

# ── spirv-cross --cpp codegen fix: nested struct definitions are emitted
# AFTER the const-array members that use them (e.g. SampleInfo defined at
# line ~63 but `std::array<SampleInfo,31>` member at line ~37). C++ processes
# in-class members in order → "incomplete type". Hoist every nested
# `struct X { ... };` to the very top of `struct Shader` (original order).
import re as _re
ctext = open(cpp).read()
m_open = _re.search(r"(    struct Shader\n    \{\n)", ctext)
if m_open:
    nested = list(_re.finditer(
        r"\n        struct [A-Za-z_]\w*\n        \{\n(?:            [^\n]+\n)+        \};\n",
        ctext))
    blocks = [mm.group(0) for mm in nested]
    for b in blocks:                     # remove from original positions
        ctext = ctext.replace(b, "\n", 1)
    ins = m_open.end()
    ctext = ctext[:ins] + "".join(b.lstrip("\n") + "\n" for b in blocks) + ctext[ins:]
    print(f"hoisted {len(blocks)} nested struct def(s) to top of Shader")
else:
    print("WARNING: 'struct Shader {' open not found — hoist skipped")

# spirv-cross --cpp emits `std::array<struct X,N> = { {..}, {..} };` with a
# SINGLE brace pair. std::array wraps a C-array member, so an array of
# aggregates needs DOUBLE braces (`{{ ... }}`) or clang reports "excess
# elements in struct initializer". Scalar arrays (float/ivec4(...)) brace-
# elide fine and are left untouched.
_n_db = 0
def _dbl(mm):
    global _n_db; _n_db += 1
    return mm.group(1) + "{{" + mm.group(2) + "}};"
ctext = _re.sub(r"(const std::array<struct \w+, \d+> \w+ = )\{(.*?)\};",
                _dbl, ctext)
if _n_db:
    print(f"double-braced {_n_db} std::array<struct> initializer(s)")
open(cpp, "w").write(ctext)
print(f"spirv-cross OK -> {cpp} ({sum(1 for _ in open(cpp))} lines)")

# Host driver: drive workgroups, collect outSamples, write WAV.
nsamples = int(seconds * SAMPLE_RATE)
ngroups = (nsamples + LOCAL_SIZE - 1) // LOCAL_SIZE
nsamples_padded = ngroups * LOCAL_SIZE
_png_bind = ""
_png_load = ""
if _png_buf:
    # Write PNG bytes to a side file the driver reads into a uint32 SSBO,
    # one byte per uint32 element (wasteful but trivially correct).
    _png_side = f"/tmp/{base}_exec.png_bytes"
    open(_png_side, "wb").write(_png_buf)
    _png_bind = f"""
    // Load PNG bytes (one byte per uint32 element, matches GLSL pngBytes[] layout).
    static std::vector<uint32_t> _png({len(_png_buf)});
    {{
        FILE *fp = fopen("{_png_side}", "rb");
        if (!fp) {{ fprintf(stderr, "Failed to open PNG bytes\\n"); return 1; }}
        for (size_t i = 0; i < _png.size(); ++i) {{
            int b = fgetc(fp); if (b < 0) break;
            _png[i] = (uint32_t)b;
        }}
        fclose(fp);
        fprintf(stderr, "Loaded %zu PNG bytes into SSBO\\n", _png.size());
    }}
    void *pngPtr = _png.data();
    spirv_cross_set_resource(shader, 0, 1, &pngPtr, sizeof(pngPtr));
"""
driver = f"""
#include "spirv_cross/external_interface.h"
#include <glm/glm.hpp>
#include <vector>
#include <cstdio>
#include <cstdint>
using namespace glm;
int main() {{
    auto *iface = spirv_cross_get_interface();
    auto *shader = iface->construct();
    static std::vector<vec2> out({nsamples_padded});
    void *optr = out.data();
    spirv_cross_set_resource(shader, 0, 0, &optr, sizeof(optr));
    {_png_bind}
    uvec3 ngrp({ngroups}u, 1u, 1u), wgid(0u,0u,0u);
    spirv_cross_set_builtin(shader, SPIRV_CROSS_BUILTIN_NUM_WORK_GROUPS, &ngrp, sizeof(ngrp));
    spirv_cross_set_builtin(shader, SPIRV_CROSS_BUILTIN_WORK_GROUP_ID, &wgid, sizeof(wgid));
    for (unsigned g = 0; g < {ngroups}u; ++g) {{ wgid.x = g; iface->invoke(shader); }}
    iface->destruct(shader);
    FILE *f = fopen("/tmp/{base}_exec.raw", "wb");
    fwrite(out.data(), sizeof(vec2), {nsamples}, f);
    fclose(f);
    // quick stats
    double pk=0, e=0; int nz=0;
    for (int i=0;i<{nsamples};++i) {{ float L=out[i].x; pk=pk>(L<0?-L:L)?pk:(L<0?-L:L); e+=L*L; if(L!=0.0f)nz++; }}
    fprintf(stderr, "rendered {nsamples} samples  peak=%.4f rmsL=%.5f nonzeroL=%d/%d\\n",
            pk, (e>0? (e/{nsamples}):0), nz, {nsamples});
    return 0;
}}
"""
drv_path = f"/tmp/{base}_exec_driver.cpp"
open(drv_path, "w").write(driver)

for src, obj in [(drv_path, f"/tmp/{base}_drv.o"), (cpp, f"/tmp/{base}_spv.o")]:
    r = subprocess.run(["c++", "-std=c++14", "-w", "-O2",
                        f"-I{SC_INC}", f"-I{GLM_INC}", "-c", "-o", obj, src],
                       capture_output=True, text=True)
    if r.returncode != 0:
        print(f"=== compile FAILED: {src} ==="); print(r.stderr[-6000:]); sys.exit(1)
exe = f"/tmp/{base}_exec"
r = subprocess.run(["c++", "-o", exe, f"/tmp/{base}_drv.o", f"/tmp/{base}_spv.o",
                    "-pthread", "-lm"], capture_output=True, text=True)
if r.returncode != 0:
    print("=== link FAILED ==="); print(r.stderr[-3000:]); sys.exit(1)
print(f"built {exe} -- running ({seconds}s = {nsamples} samples)...")

r = subprocess.run([exe], capture_output=True, text=True)
print(r.stderr.strip())
if r.returncode != 0:
    print("=== RUN FAILED ==="); print(r.stdout[-2000:]); sys.exit(1)

# convert raw f32 stereo -> 16-bit WAV
raw = open(f"/tmp/{base}_exec.raw", "rb").read()
fl = struct.unpack(f"<{len(raw)//4}f", raw)
wav = f"{TABS}/{base}_exec.wav"
w = wave.open(wav, "wb"); w.setnchannels(2); w.setsampwidth(2); w.setframerate(SAMPLE_RATE)
pcm = bytearray()
for v in fl:
    iv = max(-32768, min(32767, int(v * 32767.0)))
    pcm += struct.pack("<h", iv)
w.writeframes(bytes(pcm)); w.close()
print(f"WAV written: {wav}  ({len(fl)//2} frames, {len(fl)//2/SAMPLE_RATE:.1f}s)")
