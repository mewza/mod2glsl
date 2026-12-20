#!/usr/bin/env python3
"""
viz_json.py — load a ShaderToy-format visualizer .json and transform it into the
GLSL blocks mod_player.py injects for a --viz NN visualizer.

WHY THIS EXISTS
---------------
Every viz in mod_player.py before this was a hand-transformed copy of its source
pasted inline as a raw string (_HIVE_BUFB_GLSL and friends).  That works once and
then rots: when the source shader moves on, the copy does not, and re-doing the
transform by hand is hours of mechanical prefixing.  Disco Hive drifted a whole
day's work behind its Surrealizer original exactly this way.

So: keep the viz as its .json, and do the mechanical part here at build time.

WHAT THE TRANSFORM HAS TO DO
----------------------------
1. NAMESPACE.  mod2glsl prepends its Common tab to every pass, and Common already
   defines PI, hash-type helpers, fetchPixel and more.  Any identifier the source
   defines is a potential redefinition, so every one of them gets prefixed.
2. RIG.  Surrealizer shaders read a beat rig that does not exist here: iBeat,
   iBeatNum, iBPM, gKicksPresent, and a Buffer A full of detector state.  mod2glsl
   knows the module's EXACT tempo, so the rig is synthesized analytically instead
   of detected — see rig_shim().  This is more accurate than the original, not
   less: a tracker module's tempo is known, not estimated.
3. AUDIO.  Source shaders read an mp3 FFT texture; mod2glsl publishes its own DFT
   and loudness bands in Buffer A rows.  Channel reads get remapped, with gain,
   because mod2glsl's DFT is weaker than a ShaderToy mp3 FFT (see VIZ gain notes
   in mod_player.py).

The output is two GLSL strings: the Buffer B scene and the Image-tab _VizScene.
"""

import json
import os
import re

# ─────────────────────────────────────────────────────────────────────────────
# Identifier prefixing
# ─────────────────────────────────────────────────────────────────────────────

# Never rename these.  GLSL keywords, builtins, and the uniforms/varyings the
# host supplies.  Anything not in here that the source *defines* gets prefixed.
_GLSL_RESERVED = set("""
attribute const uniform varying buffer shared coherent volatile restrict readonly writeonly
layout centroid flat smooth noperspective patch sample break continue do for while switch
case default if else subroutine in out inout float double int void bool true false invariant
precise discard return mat2 mat3 mat4 dmat2 dmat3 dmat4 mat2x2 mat2x3 mat2x4 mat3x2 mat3x3
mat3x4 mat4x2 mat4x3 mat4x4 vec2 vec3 vec4 ivec2 ivec3 ivec4 bvec2 bvec3 bvec4 uint uvec2
uvec3 uvec4 lowp mediump highp precision sampler2D sampler3D samplerCube sampler2DShadow
struct
radians degrees sin cos tan asin acos atan sinh cosh tanh pow exp log exp2 log2 sqrt
inversesqrt abs sign floor trunc round roundEven ceil fract mod modf min max clamp mix step
smoothstep isnan isinf length distance dot cross normalize faceforward reflect refract
matrixCompMult outerProduct transpose determinant inverse lessThan lessThanEqual greaterThan
greaterThanEqual equal notEqual any all not texture textureLod texelFetch textureSize
textureGrad textureProj texture2D texture2DLod texture2DProj textureCube dFdx dFdy fwidth
main gl_FragCoord gl_FragColor gl_Position gl_PointSize gl_VertexID gl_FragDepth
iResolution iTime iTimeDelta iFrame iMouse iDate iSampleRate iChannelTime iChannelResolution
iChannel0 iChannel1 iChannel2 iChannel3 fragColor fragCoord
""".split())

# Single letters and swizzle components must never be touched: prefixing a
# swizzle turns `v.x` into `v._v30x`, which is an "illegal vector field".
_SWIZZLE = set("xyzwrgbastpq")


def _declared_names(code):
    """Every identifier this shader defines: #defines, functions, globals, consts."""
    names = set()

    # #define NAME  /  #define NAME(args)
    for m in re.finditer(r'^\s*#\s*define\s+([A-Za-z_]\w*)', code, re.M):
        names.add(m.group(1))

    # function definitions and prototypes: <type> name(
    for m in re.finditer(
            r'^\s*(?:const\s+)?(?:lowp\s+|mediump\s+|highp\s+)?'
            r'(?:void|bool|int|uint|float|double|[iub]?vec[234]|mat[234](?:x[234])?)\s+'
            r'([A-Za-z_]\w*)\s*\(', code, re.M):
        names.add(m.group(1))

    # file-scope variables: a declaration at column 0 that is not a function.
    for m in re.finditer(
            r'^(?:const\s+)?(?:lowp\s+|mediump\s+|highp\s+)?'
            r'(?:bool|int|uint|float|double|[iub]?vec[234]|mat[234](?:x[234])?)\s+'
            r'([A-Za-z_][\w\s,]*?)\s*(?:=[^;]*)?;', code, re.M):
        for part in m.group(1).split(','):
            part = part.strip().split('[')[0].strip()
            if re.fullmatch(r'[A-Za-z_]\w*', part or ''):
                names.add(part)

    # const arrays: `const float GW[3] = float[3](...)`
    for m in re.finditer(r'^\s*const\s+\w+\s+([A-Za-z_]\w*)\s*\[', code, re.M):
        names.add(m.group(1))

    names -= _GLSL_RESERVED
    names = {n for n in names if len(n) > 1 and n.lower() not in _SWIZZLE}
    return names


def prefix_identifiers(code, prefix, skip=()):
    """
    Rename every identifier the shader declares to <prefix><name>.

    The prefix deliberately carries NO trailing underscore.  Source shaders often
    name things `_energy` or `_rp`; `_v30_` + `_energy` would produce `__`, which
    GLSL reserves.  `_v30` + `_energy` stays legal and keeps `_rp` and `rp`
    distinct (stripping the underscore instead would collapse them into one name
    and cause a redefinition).

    The lookbehind on `.` is what stops swizzles being mangled: `p.xy` must not
    become `p._v30xy`.  Longest names first, so `rotatePitchAbout` is consumed
    before `rotatePitch` can match inside it.
    """
    names = _declared_names(code) - set(skip)
    for name in sorted(names, key=len, reverse=True):
        code = re.sub(r'(?<![\w.])' + re.escape(name) + r'\b', prefix + name, code)
    return code, names


# ─────────────────────────────────────────────────────────────────────────────
# The Surrealizer beat rig, synthesized from the module's known tempo
# ─────────────────────────────────────────────────────────────────────────────

def rig_shim(prefix, cfg):
    """
    GLSL that supplies everything a Surrealizer viz expects from the host rig and
    from its own Buffer A state texels.

    The important difference from the original: Surrealizer DETECTS the beat with
    BeatTracker and carries the result through a chain of state buffers, because
    it is fed arbitrary streaming audio.  mod2glsl is playing a tracker module and
    therefore KNOWS the tempo exactly.  So every beat quantity here is a closed
    form of iTime and BPM — no detector, no state, no drift, and no possibility of
    the readout disagreeing with the music.

    That also removes an entire class of bug the original has to defend against
    (missed kicks, wandering BPM, a clock that runs slow when frames are late).
    """
    p = prefix
    d = dict(
        p=p,
        beat_amp_lo=cfg.get('beat_amp_lo', 0.55),
        beat_amp_hi=cfg.get('beat_amp_hi', 1.35),
        beat_dur=cfg.get('beat_dur', 0.35),
        beat_skew=cfg.get('beat_skew', 0.45),
        gait_amt=cfg.get('gait_amt', 0.55),
        spec_gain=cfg.get('spec_gain', 4.5),
        band_floor=cfg.get('band_floor', 0.85),
        floor_cap=cfg.get('floor_cap', 0.16),
        peak_decay=cfg.get('peak_decay', 0.958),
        abs_mix=cfg.get('abs_mix', 0.45),
        spec_span=cfg.get('spec_span', 200),
        spec_prescale=cfg.get('spec_prescale', 7.0),
        env_fall=cfg.get('env_fall', 0.905),
        lit_release=cfg.get('lit_release', 2.40),
        lit_hold=cfg.get('lit_hold', 0.060),
        gate_floor=cfg.get('gate_floor', 0.40),
        band_gain=cfg.get('band_gain', 6.0),
        beat_travel=cfg.get('beat_travel', 0.18),
        spec_norm=cfg.get('spec_norm', 12.0),
        spec_curve=cfg.get('spec_curve', 0.35),
        rows_per_beat=cfg.get('rows_per_beat', 8.0),
    )
    return """
// ── host rig, synthesized from the module's exact tempo ─────────────────────
// Surrealizer detects the beat; a tracker module's tempo is KNOWN, so all of it
// is closed-form here.  BPM comes from the Common tab (the module's own tempo);
// iBPM is a live uniform when the player pushes one, so a tempo-changing song
// still tracks.
uniform float iBPM;
float {p}bpm(){{ return (iBPM > 1.0) ? iBPM : float(BPM); }}

// MUSICAL CLOCK FROM THE ROW TIMELINE.
// Not iTime*BPM/60: that assumes one fixed tempo for the whole song and drifts
// the moment a Txx (tempo) or Axx (speed) command lands.  getPosition binary-
// searches rowStartTick, which is built with every tempo AND speed change
// already baked in, so the cumulative row IS the musical position.  Dividing by
// ROWS_PER_BEAT gives a beat count that tracks the score exactly.
//
// It also settles the breakdown problem without a detector: the grid comes from
// the pattern data, so it keeps perfect time through a passage with no drums at
// all, and there is no threshold anywhere to tune or to get wrong.  Whether the
// music is currently HITTING is a separate question, answered by kicksOn below.
// TICKS, not rows.  Rows-per-beat is NOT a constant: a row lasts `speed` ticks,
// so speed 6 gives the familiar 4 rows/beat while speed 4 gives 6 — and Axx can
// change speed mid-song.  Fitting one constant to that is why the tempo read
// 187 BPM on one module and 47 on another.
//
// Ticks are the tracker's atomic time unit and there are always 24 to a quarter
// note, whatever the tempo: ticks/sec is BPM*2/5 and a quarter note is 60/BPM
// seconds, and that product is 24 for every BPM.  So counting ticks tracks Txx
// tempo changes AND Axx speed changes with no constant to tune.
#ifndef TICKS_PER_BEAT
#define TICKS_PER_BEAT 24.0
#endif
float {p}beats(){{
    Position _mp = getPosition(iTime);
    int gr = patTickOffset[_mp.songPos] + _mp.row;
    return (float(fetchTick(gr)) + clamp(_mp.tick, 0.0, 64.0)) / TICKS_PER_BEAT;
}}

// Seconds per beat, measured from THIS row's real duration and tick count, so a
// tempo or speed change is reflected on the row it happens.
float {p}ivl(){{
    Position _mp = getPosition(iTime);
    int gr = patTickOffset[_mp.songPos] + _mp.row;
    // pos.rowTime IS this row's duration in seconds — exactly what _rstAt(gr+1) -
    // _rstAt(gr) reconstructs, but without the call.  _rstAt is emitted from two
    // different paths in mod_player.py and is ABSENT for some modules (Stop.SymMOD),
    // where calling it fails the whole pass to compile.  The struct field always exists.
    float rowDur   = max(_mp.rowTime, 1e-6);
    float rowTicks = max(float(fetchTick(gr + 1) - fetchTick(gr)), 1.0);
    return TICKS_PER_BEAT * (rowDur / rowTicks);
}}
float {p}sinceBeat(){{ return fract({p}beats()) * {p}ivl(); }}

// mod2glsl publishes its DFT on Buffer A row 1 (256 bins) and pre-smoothed
// loudness bands on row 2 px 2/3/4.  The DFT is weaker than the mp3 FFT these
// shaders were tuned against (15*|X|/FFT_N), so reads are gained and clamped.
float {p}fft(float x){{
    int b = int(clamp(x, 0.0, 0.999) * float(FFT_N / 2));
    return clamp(texelFetch(iChannel1, ivec2(b, 1), 0).r * ({spec_gain} * VIZ_SPECTRUM_GAIN), 0.0, 2.0);
}}

// Row 2 px 2-4 are the pre-smoothed low/mid/high bands.  These do more than
// colour: kicksOn() and slow() are built from them, and those GATE the impulse
// (env *= gBeatOn, and drive scales the twist).  Left at unity they read small
// enough that the gate sits near zero and the whole impulse silently vanishes —
// so they carry their own gain, separate from the per-cell spectrum.
// UNGAINED band read, for the per-cell colour floor.  band() below carries a big
// gain because it drives the impulse GATE, where being too small silently kills
// the whole effect.  Reusing that same value as a colour floor pins every cell at
// maximum — the floor becomes a ceiling, all cells saturate, and the per-cell hash
// has nothing left to distinguish.  Two purposes, opposite needs, separate reads.
float {p}bandRaw(int i){{
    return clamp(texelFetch(iChannel1, ivec2(2 + i, 2), 0).r * VIZ_SPECTRUM_GAIN, 0.0, 2.0);
}}

float {p}band(int i){{
    return clamp(texelFetch(iChannel1, ivec2(2 + i, 2), 0).r
                 * ({band_gain} * VIZ_SPECTRUM_GAIN), 0.0, 2.0);
}}

// ── PER-BIN NORMALISER, copied from the source host's Buffer A ─────────────
// A static mapping of the DFT can never switch a cell off: mod2glsl's row 1 is
// already IIR-smoothed with a slow release, so scaling it just tracks a signal
// that hangs.  The host does something different — it keeps PER-BIN STATE and
// normalises each bin against its OWN rolling peak and floor, with an explicit
// attack/hold/release.  The release is what turns lights off; the rolling peak is
// why a quiet bin still reaches full brightness when it peaks for itself.
//
// State lives in this buffer's top two scanlines, read back through its own
// feedback channel — the same place the original keeps it, which is why the
// source's Image pass clamps sampling to 1.0 - 3.5/iResolution.y.
#define {p}NB        (FFT_N / 2)
#define {p}SPEC_ROW  (int(iResolution.y) - 1)
#define {p}FLOOR_ROW (int(iResolution.y) - 2)
#define {p}ATTACK    1.00
#define {p}RELEASE   {lit_release}
#define {p}HOLD      {lit_hold}

// Raw DFT for one bin, with the sparse-spectrum corrections (mild low bias, band
// average, and a floor on the cell's frequency band so an empty bin still breathes).
float {p}specRaw(int b){{
    // NO extra bias.  The source ALREADY spreads its cells logarithmically —
    // binf = exp2(mix(log2(BIN_LO), log2(BIN_HI), slot)) — which is the musically
    // correct distribution and is what makes neighbouring cells track different
    // parts of the spectrum.  Adding a low bias on top, and squeezing the result
    // into the bottom bins, piled every cell onto the bass: they then all lit
    // together on the kick, which reads as flicker rather than as spectrum.
    float _x = clamp(float(b) / float({p}NB - 1), 0.0, 1.0);
    int _c = int(_x * float({spec_span}));
    float _s = 0.0;
    // 4 bins, not 8: a wide average smooths away the very transients a rolling-peak
    // normaliser needs in order to register a hit.
    for (int _k = 0; _k < 4; _k++)
        _s += texelFetch(iChannel1, ivec2(clamp(_c + _k - 1, 0, {p}NB - 1), 1), 0).r;
    // NO band floor here.  It was a workaround for having no normaliser, and it is
    // actively harmful now: nrm = (env - fl) / (peak - fl) exists precisely to
    // subtract each bin's own baseline, so a constant floor is cancelled straight
    // back out and only leaves the cells dark.  The rolling peak already solves
    // what the floor was for — a quiet bin still reaches full brightness when it
    // peaks against its OWN history, which is the behaviour we actually wanted.
    // SCALE TO THE HOST'S RANGE.  Surrealizer reads a ctype:"mic" texture, which
    // ShaderToy delivers already normalised to 0..1 (active bins 0.3-0.9).  This
    // is a raw DFT magnitude, 0.02-0.25.  nrm is a ratio so that looks harmless,
    // but the normaliser's epsilon is ABSOLUTE:
    //     nrm = (env - fl) / max(peak - fl, 0.035)
    // At the host's scale peak-fl is ~0.4 and 0.035 never binds; at ours it is
    // ~0.03, so the epsilon dominates the denominator and CAPS nrm near 0.3 — no
    // cell can reach full brightness whatever gain follows.  Match the scale and
    // the constant behaves as it was tuned to.
    return clamp(_s * 0.25 * {spec_prescale}, 0.0, 1.0);
}}

// Writes the state scanlines.  True when this fragment IS a state texel, in which
// case the scene must output what we wrote and draw nothing else there.
bool {p}specState(vec2 F, out vec4 O){{
    ivec2 P = ivec2(F);
    float dt = clamp(iTimeDelta, 0.0, 0.05);
    if (P.y == {p}SPEC_ROW && P.x < {p}NB) {{
        float raw = {p}specRaw(P.x);
        vec4  pr  = (iFrame == 0) ? vec4(0.0, raw, 0.0, raw) : texelFetch(iChannel3, P, 0);
        float fl  = (iFrame == 0) ? raw : texelFetch(iChannel3, ivec2(P.x, {p}FLOOR_ROW), 0).x;

        // FADE FLOOR: the fade must not be shorter than the interval between spectrum
// UPDATES.  mod2glsl refreshes row 1 on tracker ticks, so on a 12.5 rows/sec
// module new data lands about every 0.08 s (~5 frames at 60 fps).  Fade faster
// than that and each cell reaches black and then waits — what you see is the
// refresh rate, read as flicker, not a fade.  Keep hold+release at or above the
// tick interval.
//
// FALL, don't snap.  The host falls its spectrum per frame before a viz ever
        // sees it (SURREAL_FALL in its uniform block), so values glide between
        // levels.  mod2glsl's row 1 releases at 0.20-0.75 per bin instead — the
        // upper bins drop to zero almost instantly — so the envelope has to supply
        // the glide here or cells blink rather than fade.
        float env  = max(raw, pr.y * {env_fall});
        // Peak decay = how long the reference is remembered.  The host's 0.9970 is
        // ~4 s, which suits a transient-rich live FFT; our input is pre-smoothed,
        // so a reference that old sits above anything the bin can reach again.
        float peak = max(env, pr.w * {peak_decay});

        // CAP THE FLOOR.  The host feeds this a raw FFT full of transients, so its
        // floor sits far below the envelope.  mod2glsl's row 1 arrives ALREADY
        // IIR-smoothed (attack 0.92, release 0.20-0.75), so env is smooth, the
        // floor creeps up to meet it, and (env - fl) collapses — every bin goes
        // quiet no matter how loud the music is.  Never let the floor claim more
        // than part of the range, so there is always something left to normalise.
        fl = min(fl, peak * {floor_cap});
        float nrm  = clamp((env - fl) / max(peak - fl, 0.035), 0.0, 1.0);

        // PARTIAL normalisation.  Pure per-bin normalising divides every bin by its
        // OWN peak, so a quiet bin and a loud one both reach 1.0 — which is what
        // makes quiet bins visible, but it also erases the loudness DIFFERENCES
        // between cells and leaves the tunnel at one flat brightness.  Blending in
        // an absolute measure restores that variation: quiet bins still light, loud
        // ones light harder.
        nrm = mix(nrm, clamp(env, 0.0, 1.0), {abs_mix});

        float lit = pr.x;
        if (nrm > lit) lit = mix(lit, nrm, {p}ATTACK);
        else           lit = max(nrm, lit - {p}RELEASE * dt);   // <- lights going OUT

        float held = (nrm > pr.x) ? 1.0 : max(pr.z - dt / {p}HOLD, 0.0);
        if (held > 0.0) lit = max(lit, pr.x);

        O = vec4(lit, env, held, peak);
        return true;
    }}
    if (P.y == {p}FLOOR_ROW && P.x < {p}NB) {{        // slowly-rising noise floor
        float env = texelFetch(iChannel3, ivec2(P.x, {p}SPEC_ROW), 0).y;
        float pr  = (iFrame == 0) ? env : texelFetch(iChannel3, P, 0).x;
        // Rises slower than the host's 1.0010: its input is transient-rich, ours is
        // pre-smoothed, so a floor that climbs at the host's rate catches the
        // envelope and mutes the bin.
        O = vec4(min(env, pr * 1.0003 + 0.000005), 0.0, 0.0, 0.0);
        return true;
    }}
    return false;
}}

// Read back what the source expects: .x lit  .y env  .z held  .w peak — already
// normalised 0..1, so its a*a*a and pow(a,GAMMA) curve works as designed and no
// scaling of mine belongs here.
vec4 {p}specbin(int b){{
    return texelFetch(iChannel3, ivec2(clamp(b, 0, {p}NB - 1), {p}SPEC_ROW), 0);
}}

// Beat envelope: the original captures a per-kick strength and shapes it with
// sin(pi*phase^skew) — a self-terminating pulse, peak skewed early for a fast
// attack.  Reproduced exactly, with the strength coming from the low band
// instead of a detector ratio.
float {p}env(){{
    float ph = clamp({p}sinceBeat() / {beat_dur}, 0.0, 1.0);
    float amp = clamp(mix({beat_amp_lo}, {beat_amp_hi}, {p}band(0)), {beat_amp_lo}, {beat_amp_hi});
    return (ph < 1.0) ? sin(3.14159265 * pow(ph, {beat_skew})) * amp : 0.0;
}}

// TRAVEL CLOCK.  The camera flies on TUN_BASE*gait + TUN_BEAT*smBeats, so
// d(smBeats)/dt IS the beat-driven speed.  Feeding it the raw beat count makes
// the tunnel cover TUN_BEAT * BPM/60 units per second — about 50 at 131 BPM,
// against a shader whose own notes target ~27 peak and warn that past ~29 the
// rows alias and MORE speed reads as LESS.  So a beat advances it by
// BEAT_TRAVEL, not by 1.  The exponential gives the shape the original's damped
// follower had: a surge just after the beat that settles before the next.
float {p}smBeats(){{
    float b = {p}beats();
    return (floor(b) + (1.0 - exp(-fract(b) * 6.0))) * {beat_travel};
}}

// The organic gait: same three-sine breathing profile as the original, same
// average rate, so travel never stalls or reverses.
float {p}gait(){{
    float t = iTime;
    float g = 1.0 + {gait_amt} * (0.55 * sin(t * 0.16) + 0.30 * sin(t * 0.37 + 1.7)
                                + 0.15 * sin(t * 0.71 + 4.2));
    return max(g, 0.15);
}}
float {p}gaitT(){{
    // integral of the gait profile — closed form, so it needs no state
    float t = iTime;
    return t + {gait_amt} * (-0.55 / 0.16 * (cos(t * 0.16) - 1.0)
                             -0.30 / 0.37 * (cos(t * 0.37 + 1.7) - cos(1.7))
                             -0.15 / 0.71 * (cos(t * 0.71 + 4.2) - cos(4.2)));
}}

// Slow beat level: a seconds-long average of the envelope.  The original runs an
// IIR follower across frames; with a known tempo the mean of the pulse shape over
// one beat is a constant, so the only thing that actually varies is the band
// energy driving it.  Smoothed here with the band's own smoothing.
float {p}slow(){{ return clamp(max({p}band(0) * 1.10, {gate_floor}), 0.0, 1.0); }}

// gKicksPresent: the original watches for onsets going quiet.  Here a module is
// either playing or it is not, so gate on total loudness — same intent, and it
// still shuts the impulse off through a silent passage.
float {p}kicksOn(){{
    // FROM THE SCORE when available: Buffer A row 68 .z is 1 while notes are being
    // triggered and decays over ~1.2 s once they stop — exact through a breakdown,
    // no threshold to get wrong.  .w is a presence MARKER written by that scan, so
    // if the scan was not injected (older build, or a module on a different emit
    // path) this falls back to the loudness gate instead of silently reporting
    // "no beats" and switching the whole impulse off.
    vec4 sc = texelFetch(iChannel1, ivec2(0, 68), 0);
    if (sc.w > 0.5) return clamp(sc.z, 0.0, 1.0);
    float e = {p}band(0) + {p}band(1) + {p}band(2);
    return max(smoothstep(0.002, 0.020, e), {gate_floor});
}}
""".format(**d)


# ─────────────────────────────────────────────────────────────────────────────
# The VERTIGO ShaderToy+ rig (Surrealizer's host API)
# ─────────────────────────────────────────────────────────────────────────────

# Surrealizer publishes the spectrum and waveform as uniform ARRAYS, not as a
# texture: iData[] / iWave[] / iCaps[] / iCapTops[], SURREAL_COLS wide.  A viz
# written against that host reads iData[i] directly, so supplying a texture is
# not enough — nothing would resolve.
#
# GLSL has no way to make a subscript call a function, so the transform rewrites
# the subscripts themselves: iData[i] becomes {p}iData(i), backed by mod2glsl's
# Buffer A rows.  That keeps the cost at one fetch per read instead of the 256
# fetches per pixel that populating a real array would need.
_RIG_ARRAYS = ('iData', 'iWave', 'iCaps', 'iCapTops',
               'iSongTitle', 'iStationTitle', 'iStreamTitle', 'iBPMTitle')


def rewrite_rig_arrays(code, prefix, names=_RIG_ARRAYS):
    """Turn `iData[expr]` into `{p}iData(expr)`, matching brackets properly."""
    for nm in names:
        out, i = [], 0
        while True:
            j = code.find(nm + '[', i)
            if j < 0:
                out.append(code[i:])
                break
            # must be a whole identifier, not the tail of a longer one
            if j > 0 and (code[j - 1].isalnum() or code[j - 1] in '_.'):
                out.append(code[i:j + len(nm) + 1]); i = j + len(nm) + 1; continue
            out.append(code[i:j])
            k, depth = j + len(nm), 0
            while k < len(code):
                if code[k] == '[':
                    depth += 1
                elif code[k] == ']':
                    depth -= 1
                    if depth == 0:
                        break
                k += 1
            out.append('%s%s(%s)' % (prefix, nm, code[j + len(nm) + 1:k]))
            i = k + 1
        code = ''.join(out)
    return code


def rig_arrays_glsl(prefix, cfg):
    """Backing functions for the rig's uniform arrays."""
    return """
// ── VERTIGO rig arrays, backed by mod2glsl's Buffer A rows ─────────────────
#ifndef SURREAL_COLS
#define SURREAL_COLS 256
#endif
#ifndef SURREAL_ROWS
#define SURREAL_ROWS 1
#endif
#ifndef SURREAL_SPACING
#define SURREAL_SPACING 1
#endif
#ifndef SURREAL_CAPS_FALL
#define SURREAL_CAPS_FALL 1.32
#endif
#ifndef SURREAL_FALL
#define SURREAL_FALL 0.15
#endif

// iData[] — the band spectrum.  mod2glsl's row 1 is a linear-frequency DFT of
// FFT_N/2 bins; the host's array is SURREAL_COLS wide, so the index is scaled
// across.  Gained, because this DFT (15*|X|/FFT_N) reads far weaker than the
// smoothed mp3 FFT these shaders were tuned against.
float {p}iData(int i){{
    int nb = FFT_N / 2;
    int b  = int(float(clamp(i, 0, SURREAL_COLS - 1)) * (float(nb - 1) / float(SURREAL_COLS - 1)));
    return clamp(texelFetch(iChannel1, ivec2(b, 1), 0).r * ({spec_gain} * VIZ_SPECTRUM_GAIN), 0.0, 2.0);
}}

// iWave[] — the PCM oscilloscope.  Row 70 alpha carries the waveform, biased so
// silence sits at 0.5; the host's array is signed around zero.
float {p}iWave(int i){{
    int w = int(iChannelResolution[1].x);
    int x = clamp(int(float(clamp(i, 0, SURREAL_COLS - 1)) * float(max(w - 1, 1)) / float(SURREAL_COLS - 1)), 0, max(w - 1, 0));
    return (texelFetch(iChannel1, ivec2(x, 70), 0).a - 0.5) * 2.0 * VIZ_OSCILLOSCOPE_GAIN;
}}

// iCaps[] / iCapTops[] — the host falls these slowly toward the bars, which needs
// per-frame state.  There is none here, so they track the spectrum directly: caps
// sit on the bar rather than hanging above it.  Vizzes that draw caps still draw
// them; they just do not lag.
float {p}iCaps(int i){{ return {p}iData(i); }}
float {p}iCapTops(int i){{ return {p}iData(i); }}

// Title strings: the host packs characters as ints.  mod2glsl has no stream
// metadata, so these read empty and any title a viz draws is blank.
int {p}iSongTitle(int i){{ return 0; }}
int {p}iStationTitle(int i){{ return 0; }}
int {p}iStreamTitle(int i){{ return 0; }}
int {p}iBPMTitle(int i){{ return 0; }}
#define iSongTitleLen 0
#define iStationTitleLen 0
#define iStreamTitleLen 0
#define iBPMTitleLen 0
""".format(p=prefix, spec_gain=cfg.get('spec_gain', 3.5))


def rig_scalars_glsl(prefix):
    """
    Every scalar the VERTIGO host publishes, mapped onto the synthesized clock.

    Taken from Surrealizer's shaders/fragment_base_uniforms.glsl so a viz written
    against that host finds all of them, not just the ones Hive happened to use.
    iScale / iOrigin / uSceneRot / uSceneRoll are NOT defined here — mod2glsl's
    player pushes those for real (the camera hook), so they are declared as
    uniforms and left alone.
    """
    p = prefix
    return """
// ── VERTIGO rig scalars ────────────────────────────────────────────────────
uniform float iScale;        // camera — pushed for real by the player's hook
uniform vec2  iOrigin;
uniform vec2  uSceneRot;
uniform float uSceneRoll;

#define iBeat        ({p}beats() * {p}ivl())   // iTime with the beat fused in
#define iBeatNum     floor({p}beats())
#define iBeatPrev    max(floor({p}beats()) - 1.0, 0.0)
#define iBeatDet     (({p}sinceBeat() < iTimeDelta) ? 1.0 : 0.0)
#define iBeatNrg     {p}band(0)
#define iBeatAvg     {p}slow()
#define iBeatTHR     0.5
#define gKicksPresent {p}kicksOn()
#define gAutorotate  0.0
#define iAutoRotate  0
#define iGlobalTime  iTime
#define iFrameRate   (1.0 / max(iTimeDelta, 1e-4))
#ifndef VIZ_OSCILLOSCOPE_GAIN
#define VIZ_OSCILLOSCOPE_GAIN 1.0
#endif
""".format(p=p)


# The nine Buffer A state texels the Hive scene reads, expressed against the rig
# above.  Keyed (x, row) -> GLSL vec4.  Anything not listed resolves to vec4(0).
#
# This table IS the port: it is the contract between what the source shader asks
# Buffer A for and what mod2glsl can answer.  Keeping it as data rather than as
# edits scattered through 850 lines of copied GLSL is the whole point of the
# loader — when the source changes, only this needs review.
HIVE_STATE = {
    # (0,1) kick detector: .x rolling average, .y one-frame trigger
    (0, 1): '{p}vec4KICK',
    # (1,1)-(3,1) bands: .x smoothed, .y instant
    (1, 1): 'vec4({p}band(0), {p}band(0), 0.0, 0.0)',
    (2, 1): 'vec4({p}band(1), {p}band(1), 0.0, 0.0)',
    (3, 1): 'vec4({p}band(2), {p}band(2), 0.0, 0.0)',
    # (4,1) musical clock: .x kick count, .y settling kick, .z sub-beat phase, .w travel
    (4, 1): 'vec4(floor({p}beats()), {p}env(), fract({p}beats()), {p}beats())',
    # (5,1) impulse: .x env, .y beat number, .z captured amp, .w phase 0..1
    (5, 1): 'vec4({p}env(), floor({p}beats()), 1.0, clamp({p}sinceBeat()/0.35, 0.0, 1.0))',
    # (6,1) .x gated clock, .y smoothed kicks-present, .z slow level, .w time since kick
    (6, 1): 'vec4({p}gaitT(), {p}kicksOn(), {p}slow(), {p}sinceBeat())',
    # (7,1) beat distance and gait, each split int/frac for fp16 headroom
    (7, 1): 'vec4(floor({p}smBeats()), fract({p}smBeats()), floor({p}gaitT()), fract({p}gaitT()))',
    # (8,1) measured beat interval — exact here, not measured
    (8, 1): 'vec4({p}ivl(), 0.0, 0.0, 0.0)',
}


def _kick_helper(prefix):
    """A one-frame kick trigger on the tempo grid, for state texel (0,1)."""
    p = prefix
    return """
// One-frame kick pulse on the tempo grid.  iTimeDelta gives the frame length, so
// "did a beat boundary fall inside this frame" is exact regardless of frame rate.
vec4 {p}kickv(){{
    float b  = {p}beats();
    float db = max(iTimeDelta, 1e-4) * {p}bpm() / 60.0;
    float hit = (fract(b) < db) ? 1.0 : 0.0;
    return vec4({p}band(0), hit, 0.0, 0.0);
}}
#define {p}vec4KICK {p}kickv()
""".format(p=p)


# Run this AFTER prefixing: texelFetch and iChannelN are both reserved names, so
# prefixing leaves these calls untouched and the pattern still matches.
def _state_re(channel):
    return re.compile(
        r'texelFetch\(\s*%s\s*,\s*ivec2\(\s*(\d+)\s*,\s*(\d+)\s*\)\s*,\s*0\s*\)' % channel)


def remap_state_reads(code, table, prefix, channel='iChannel0'):
    """Replace the source's Buffer A state reads with the rig's closed forms."""
    missing = set()

    def sub(m):
        key = (int(m.group(1)), int(m.group(2)))
        expr = table.get(key)
        if expr is None:
            # An unmapped state texel is a real gap, not something to paper over
            # silently — the caller reports it rather than shipping a black scene.
            missing.add(key)
            return 'vec4(0.0)'
        return '(' + expr.format(p=prefix) + ')'

    return _state_re(channel).sub(sub, code), missing


# ─────────────────────────────────────────────────────────────────────────────
# Assembly
# ─────────────────────────────────────────────────────────────────────────────

# mod2glsl prepends its Common tab to every pass.  Common's getPosition/getByte
# reference fetchPixel, which only the sound path defines, so a viz pass has to
# satisfy the symbol or the program fails to link.  And for --png builds Common is
# the base64 VQ blob, which curates its #define block down to an allowlist and
# silently drops anything else — so a pass that needs VIZ_SPECTRUM_GAIN has to
# carry its own copy rather than trusting Common to have it.
_PREAMBLE_COMMON = """// ── generated by viz_json.py — do not hand-edit, edit the source .json ──────
#ifndef VIZ_SPECTRUM_GAIN
#define VIZ_SPECTRUM_GAIN 1.0
#endif
#ifndef BPM
#define BPM 125.0
#endif
#ifndef VIZ_OSCILLOSCOPE_GAIN
#define VIZ_OSCILLOSCOPE_GAIN 1.0
#endif
"""

# Buffer B ONLY.  Common's getPosition/getByte reference fetchPixel, and a viz
# pass has no real one, so the symbol has to be satisfied or the program will not
# link.
#
# This must NEVER go in the Image tab.  mod_player.py injects the pattern helpers
# (getNote, rowSeekCum — which Common moves per-pass because they depend on the
# pass's own fetchPixel macro) behind a guard:
#
#     if 'int fetchPixel(' not in _src:   ...inject _getbyte_proxy + _pat_funcs_src...
#
# so emitting a stub here makes that guard believe the Image tab already has a
# fetchPixel, skips the whole injection, and leaves getNote/rowSeekCum undefined
# while the tracker overlay still calls them.  The build succeeds and the shader
# fails to compile in the browser.
_PREAMBLE_BUF = _PREAMBLE_COMMON + """#undef fetchPixel
int fetchPixel(int pi){ return 0; }
"""


def apply_define_overrides(code, prefix, overrides):
    """
    Retune the source's #defines for mod2glsl WITHOUT editing the .json.

    The .json is a verbatim copy of the upstream shader, so anything changed
    inside it is lost the next time the shader is re-exported — which is the
    exact rot this loader exists to stop.  Host-specific tuning belongs here.
    """
    for name, val in (overrides or {}).items():
        code = re.sub(r'(#define\s+%s%s\s+)([-\d.]+)' % (re.escape(prefix), re.escape(name)),
                      lambda m: m.group(1) + str(val), code, count=1)
    return code


def build(json_path, viznum, cfg=None):
    """
    Transform a viz .json into the two GLSL blocks mod_player.py injects.

    Returns (bufb_glsl, scene_glsl, report).  `report` carries what the transform
    had to assume, so a stale or unmappable source surfaces as a message instead
    of as a black screen.
    """
    cfg = cfg or {}
    info = load(json_path, viznum, cfg)
    p = info['prefix']
    table = cfg.get('state_table', HIVE_STATE)
    report = {'prefixed': 0, 'missing_state': set(), 'unresolved': []}

    # ── Buffer B: the scene ──────────────────────────────────────────────────
    # mainImage is NOT prefixed here: this pass is a real render pass and the
    # player calls mainImage on it.  Namespacing it leaves the pass with no entry
    # point, which links but draws nothing — a silent black viz.  (The Image pass
    # below is the opposite case: there mainImage IS prefixed, because it becomes
    # the body of _VizScene rather than a pass of its own.)
    scene, names = prefix_identifiers(info['scene_src'], p, skip=('mainImage',))
    report['prefixed'] = len(names)

    # Uniform-array reads first (iData[i] -> {p}iData(i)), then the channel
    # rewrites.  Order matters only in that the array rewrite must not see text
    # the channel rewrite has already replaced.
    scene = rewrite_rig_arrays(scene, p)

    sin = info['inputs'].get(info['scene_pass'], {})
    for ch, (ctype, _id) in sin.items():
        chan = 'iChannel%s' % ch
        if (ctype or '').lower() in _AUDIO_CTYPES:
            scene = remap_audio_channel(scene, p, chan)
            report.setdefault('audio_channels', []).append(chan)

    # UNBOUND CHANNELS MUST READ BLACK, exactly as they did in the source host.
    # A channel the source never declared was returning zero there, so any code
    # reading it was dormant.  Binding it here to something plausible does not
    # restore intent — it ENABLES a path the original never ran.  Hive's Buffer B
    # declares only ch0, so its `texture(iChannel3,...)` feedback read black and
    # `col = max(col, prv * FEEDBACK)` was a no-op; wiring ch3 to the buffer
    # itself switched on a FEED_ZOOM 1.005 resample of the previous frame, which
    # splits a cell's COLOUR across a seam while leaving its geometry intact.
    declared = set(sin.keys())
    for ch in range(4):
        if ch not in declared and str(ch) not in {str(k) for k in declared}:
            chan = 'iChannel%d' % ch
            if re.search(r'(?<![\w.])%s\b' % chan, scene):
                scene = replace_call(scene, 'texture', chan, 'vec4(0.0)')
                scene = replace_call(scene, 'texelFetch', chan, 'vec4(0.0)')
                scene = replace_call(scene, 'textureSize', chan, 'ivec2(1, 1)')
                report.setdefault('unbound_channels', []).append(chan)

    # The state buffer's row 0 is its host's spectrum, read per-cell with a
    # variable index; the constant-index table below cannot express that.
    scene = remap_spectrum_row(scene, p, 'iChannel0')

    # The normaliser's state scanlines have to be WRITTEN as well as read, and the
    # only pass that runs per-pixel here is the scene's own mainImage — so inject
    # the write at the top of it.  Without this the rows are never populated and
    # every bin reads back zero, which looks exactly like "no spectral data".
    m_mi = re.search(r'void\s+mainImage\s*\(\s*out\s+vec4\s+(\w+)\s*,\s*in\s+vec2\s+(\w+)\s*\)\s*\{',
                     scene)
    if m_mi:
        outv, inv = m_mi.group(1), m_mi.group(2)
        inject = ('\n    { vec4 _stv; if (%sspecState(%s, _stv)) { %s = _stv; return; } }\n'
                  % (p, inv, outv))
        scene = scene[:m_mi.end()] + inject + scene[m_mi.end():]
        report['state_write'] = True
    else:
        report['state_write'] = False
    scene, miss = remap_state_reads(scene, table, p, 'iChannel0')
    report['missing_state'] |= miss

    rig = (rig_shim(p, cfg) + _kick_helper(p)
           + audio_glsl(p, cfg) + rig_arrays_glsl(p, cfg) + rig_scalars_glsl(p))

    # Source-level patches, kept here so the .json stays a verbatim upstream copy.
    for _old, _new in (cfg.get('patches') or []):
        _o = _old.replace('{p}', p); _n = _new.replace('{p}', p)
        if scene.count(_o) == 1:
            scene = scene.replace(_o, _n)
            report.setdefault('patched', []).append(_o[:40])
        else:
            report.setdefault('patch_missed', []).append((_o[:40], scene.count(_o)))

    scene = apply_define_overrides(scene, p, cfg.get('defines'))
    bufb = _PREAMBLE_BUF + rig + "\n" + scene

    # ── Image: the source's own tonemap becomes _VizScene ────────────────────
    scene_glsl = ''
    if info['image_src']:
        img, inames = prefix_identifiers(info['image_src'], p)
        # In the source, Image reads ch0 = the scene buffer and ch1 = state.
        # Under mod2glsl the scene lands on iChannel3 (ch1 stays mod2glsl's
        # Buffer A, which is where the rig reads its audio from anyway).
        img = rewrite_rig_arrays(img, p)
        img = re.sub(r'\biChannel0\b', 'iChannel3', img)
        img, miss2 = remap_state_reads(img, table, p, 'iChannel1')
        report['missing_state'] |= miss2
        img = apply_define_overrides(img, p, cfg.get('defines'))
        scene_glsl = _PREAMBLE_COMMON + rig + "\n" + img + """
vec3 _VizScene(vec2 fragCoord)
{{
    vec4 o = vec4(0.0);
    {p}mainImage(o, fragCoord);
    return o.rgb;
}}
""".format(p=p)

    # A rig name counts as resolved if the shim either #defines it or declares it
    # as a uniform — iBPM is a real uniform the player pushes, not a macro.
    for tok in ('gKicksPresent', 'iBeatNum', 'iBPM', 'iBeat'):
        used = re.search(r'(?<![\w.])' + tok + r'\b(?!\w)', scene)
        supplied = ('#define ' + tok) in rig or re.search(r'uniform\s+\w+\s+' + tok + r'\b', rig)
        if used and not supplied:
            report['unresolved'].append(tok)

    return bufb, scene_glsl, report


# ─────────────────────────────────────────────────────────────────────────────
# Channel remapping
# ─────────────────────────────────────────────────────────────────────────────

# ShaderToy's audio texture convention, which Surrealizer follows: an input of
# ctype "mic" / "music" / "musicstream" is a 2-row texture — row 0 is the FFT
# spectrum, row 1 is the PCM waveform.  mod2glsl publishes the same two things on
# its own Buffer A (DFT on row 1, waveform on row 70), so an audio channel is
# remapped rather than bound.
_AUDIO_CTYPES = ('mic', 'music', 'musicstream')


def audio_glsl(prefix, cfg):
    """Readers matching the ShaderToy audio-texture layout."""
    return """
// ── audio channel (ctype mic/music): row 0 = FFT, row 1 = waveform ─────────
vec4 {p}audioFetch(int x, int row, int w){{
    if (row == 0) {{
        int nb = FFT_N / 2;
        int b  = int(float(clamp(x, 0, max(w - 1, 1))) * (float(nb - 1) / float(max(w - 1, 1))));
        float m = clamp(texelFetch(iChannel1, ivec2(clamp(b, 0, nb - 1), 1), 0).r
                        * ({spec_gain} * VIZ_SPECTRUM_GAIN), 0.0, 2.0);
        return vec4(m, m, m, m);
    }}
    int ww = int(iChannelResolution[1].x);
    int xx = clamp(x, 0, max(ww - 1, 0));
    float v = texelFetch(iChannel1, ivec2(xx, 70), 0).a;
    return vec4(v, v, v, v);
}}
vec4 {p}audioTex(vec2 uv){{
    int w = int(iChannelResolution[1].x);
    int x = int(clamp(uv.x, 0.0, 0.999) * float(max(w - 1, 1)));
    return {p}audioFetch(x, (uv.y < 0.5) ? 0 : 1, max(w, 1));
}}
""".format(p=prefix, spec_gain=cfg.get('spec_gain', 3.5))


def remap_audio_channel(code, prefix, channel):
    """Point every read of an audio-typed channel at the rig's readers."""
    code = re.sub(r'texelFetch\(\s*%s\s*,\s*ivec2\(([^,]+),\s*(\d+)\s*\)\s*,\s*0\s*\)' % channel,
                  lambda m: '%saudioFetch(int(%s), %s, FFT_N / 2)' % (prefix, m.group(1).strip(), m.group(2)),
                  code)
    code = re.sub(r'texture\(\s*%s\s*,' % channel, '%saudioTex(' % prefix, code)
    code = re.sub(r'textureSize\(\s*%s\s*,\s*0\s*\)' % channel, 'ivec2(FFT_N / 2, 2)', code)
    return code


def replace_call(code, fname, first_arg, repl):
    r"""
    Replace every `fname(first_arg, ...)` with `repl`, matching brackets.

    A regex cannot do this either: `texture(iChannel3, (uv-0.5)*ZOOM+0.5)` has a
    nested paren, so a non-greedy `[^;]*?\)` stops at the inner `)` and leaves the
    tail of the expression dangling — which compiles as a dimension mismatch and a
    syntax error several lines later, nowhere near the actual edit.
    """
    out, i = [], 0
    needle = fname + '('
    while True:
        j = code.find(needle, i)
        if j < 0:
            out.append(code[i:])
            return ''.join(out)
        if j > 0 and (code[j - 1].isalnum() or code[j - 1] in '_.'):
            out.append(code[i:j + len(needle)]); i = j + len(needle); continue
        k, depth = j + len(needle) - 1, 0
        while k < len(code):
            if code[k] == '(':
                depth += 1
            elif code[k] == ')':
                depth -= 1
                if depth == 0:
                    break
            k += 1
        args = _split_top_level(code[j + len(needle):k])
        if args and args[0] == first_arg:
            out.append(code[i:j]); out.append(repl); i = k + 1
        else:
            out.append(code[i:k + 1]); i = k + 1


def _split_top_level(arg):
    """Split `a, b` on the comma that is not inside brackets."""
    depth, out, cur = 0, [], []
    for ch in arg:
        if ch in '([':
            depth += 1
        elif ch in ')]':
            depth -= 1
        if ch == ',' and depth == 0:
            out.append(''.join(cur)); cur = []
        else:
            cur.append(ch)
    out.append(''.join(cur))
    return [x.strip() for x in out]


def scan_texelfetch(code, channel):
    """
    Find every `texelFetch(channel, ivec2(A, B), 0)` and return
    (start, end, A, B) with A and B split at the TOP-LEVEL comma.

    A regex cannot do this: the index expression routinely contains commas of its
    own — `ivec2(int(clamp(u, 0.0, 1.0) * float(W - 1)), 0)` — so `[^,]+` stops at
    the first inner comma and the read is silently left unmapped.  That is exactly
    what left the per-cell spectrum lookup pointing at an unbound channel.
    """
    hits, i = [], 0
    needle = 'texelFetch('
    while True:
        j = code.find(needle, i)
        if j < 0:
            return hits
        k, depth = j + len(needle) - 1, 0
        while k < len(code):
            if code[k] == '(':
                depth += 1
            elif code[k] == ')':
                depth -= 1
                if depth == 0:
                    break
            k += 1
        args = _split_top_level(code[j + len(needle):k])
        i = k + 1
        if len(args) >= 2 and args[0] == channel and args[1].startswith('ivec2('):
            inner = _split_top_level(args[1][len('ivec2('):-1])
            if len(inner) == 2:
                hits.append((j, k + 1, inner[0], inner[1]))


def remap_spectrum_row(code, prefix, channel):
    """
    The state buffer's row 0 is its host's spectrum, read with a VARIABLE bin
    index (one bin per cell).  A constant-index state table cannot express that,
    so it gets its own rewrite — this is what was leaving hexagons unlit.
    """
    code = re.sub(r'textureSize\(\s*%s\s*,\s*0\s*\)' % channel, 'ivec2(FFT_N / 2, 2)', code)
    for st, en, a, b in reversed(scan_texelfetch(code, channel)):
        if b.strip() == '0':
            code = code[:st] + '%sspecbin(int(%s))' % (prefix, a) + code[en:]
    return code


def load(json_path, viznum, cfg=None):
    """
    Read a ShaderToy-format viz .json and return the GLSL mod_player.py needs.

    Returns dict with:
      bufb    — Buffer B scene source (self-feedback on iChannel3, audio on iChannel1)
      scene   — Image-tab _VizScene body (the source's Image pass, sampling Buffer B)
      names   — identifiers that were prefixed (for diagnostics)
    """
    cfg = cfg or {}
    prefix = cfg.get('prefix', '_v%d' % viznum)

    with open(json_path) as fh:
        doc = json.load(fh)
    top = doc[0] if isinstance(doc, list) else doc
    passes = {p['name']: p.get('code', '') for p in top['renderpass']}

    scene_src = passes.get(cfg.get('scene_pass', 'Buffer B'), '')
    image_src = passes.get(cfg.get('image_pass', 'Image'), '')
    if not scene_src:
        raise ValueError('%s: no scene pass found' % json_path)

    inputs = {}
    for rp in top['renderpass']:
        inputs[rp['name']] = {i.get('channel'): (i.get('ctype'), i.get('id'))
                              for i in (rp.get('inputs') or [])}

    return {
        'prefix': prefix,
        'scene_src': scene_src,
        'image_src': image_src,
        'passes': list(passes),
        'inputs': inputs,
        'scene_pass': cfg.get('scene_pass', 'Buffer B'),
    }


if __name__ == '__main__':
    import sys
    src = sys.argv[1] if len(sys.argv) > 1 else \
        '/Users/demos/Documents/Surrealizer.Jul.6/shaders/program6.prog'
    info = load(src, 30)
    print('passes:', info['passes'])
    code, names = prefix_identifiers(info['scene_src'], info['prefix'])
    print('prefixed %d identifiers' % len(names))
    print('sample:', sorted(names)[:12])
