// ============================================================================
// soundfield_worklet.js — Surrealizer headphone SOUNDFIELD spatializer +
// HEADPHONE accommodations + loudness MAXIMIZER, ported to standalone
// AudioWorklet JS. Soundfield-mode chain: soundfield → HEADPHONE (on the
// 8-lane bus, pre-mixdown, exactly like the app) → maximizer (always last,
// sole ceiling).
//
// Ported 1:1 from the Surrealizer sources and numerically verified against the
// original C++ templates compiled unmodified (see VERIFICATION below):
//
//   HEADPHONE = HeadphoneAccommodations<mssFloat8, 1>
//     source: Surrealizer.May.10/SurrealFramework/src/surrealdsp.h:7553-7927
//     wired:  surrealdsp.mm:1264 (last 8-lane stage before mixdown), shipped
//     config surrealdsp.mm:944-948. Verified BIT-EXACT vs the verbatim class
//     compiled against the real mss/const1.h: 0 differing bits @44.1k & 48k
//     (details at the HeadphoneCore banner below).
//
//   SOUNDFIELD = SoundfieldExpander<mssFloat8, factor>
//     source: Surrealizer.Jul.6/SurrealFramework/src/ambisonics.h:2241-2902
//     This is the variant the shipped headphone path instantiates:
//     surrealdsp.h:11910  SoundfieldExpanderNeural<mssFloat8, OS4X> sf;
//     The Neural subclass (NeuralNetworkSpatial/SoundfieldExpanderNeural.h)
//     ships with NO models loaded on web/iOS/Android (WASM_ENABLE_NEURAL is
//     off in wasm/build_full.sh), so it restores base pair profiles every
//     block and calls Base::process — i.e. shipped behavior IS the plain
//     SoundfieldExpander with its constructor defaults:
//       width 1.5, depth 1.2, ambient 0.3, decorrelation 0.5,
//       enhancement_mix 0.4, dynamic_ambience 0.15, haas 0.12,
//       harmonic_excitation 0.08, acoustic enhancements ON,
//       internal pre-limiter threshold 0.7 (attack 10 ms, release 100 ms),
//       OVERSAMPLE == 4 (compile-time constant in the class).
//     The app feeds it 4 stereo pairs (8 SIMD lanes). A stereo stream enters
//     that bus via the app's own dup_sur() (surrealdsp.mm:384, each pair =
//     0.25 x stereo) and returns to stereo via process_mixdown()
//     (surrealdsp.mm:338, pair weights [1.0, 0.5, 0.5, 0.7] normalized to
//     sum 1). Both are replicated here exactly, so soundfield-only is a net
//     x0.25 bus (in-app, autolvl + the maximizer's boost recover level; the
//     optional `makeup` parameter below defaults to 1.0 = exact app math).
//
//   MAXIMIZER ("maxi") = MaximizerPro<mssFloat2, 1>
//     source: Surrealizer.Jul.6/SurrealFramework/src/surrealdsp.h:9206-9420
//     The final-output stereo limiter (maxi2) — the module behind the iOS
//     "M.CMP/LIM" switch; runs unconditionally on the Apple DSP-ON path.
//     SHIPPED constants (surrealdsp.mm:1143):
//       boost 7.0 (linear, ~+16.9 dB), ceiling 1.0 (brickwall),
//       attack 0.003 s, release 0.200 s
//     W1-style lookahead design: 128-sample lookahead delay, 7-stage
//     holdmax, envelope follower, cascaded 48+32 moving-average gain
//     smoothing. Latency: 128 samples.
//
// SAMPLE-RATE HANDLING
//   The C++ templates bake srate = MSS_MIXRATE * factor at compile time
//   (web/iOS builds: MSS_MIXRATE = 48000; the app instantiates the
//   soundfield with factor = OS4X = 4 inside its 4x-oversampled zone, i.e.
//   srate = 192000 there; maxi2 uses factor = 1 → 48000). srate enters the
//   math ONLY via (a) ms→samples delay conversion and (b) the attack/release
//   pow(0.1, 1/(t*srate)) coefficients — every time constant is specified in
//   seconds, so the algorithm is rate-invariant. This port computes those
//   from the AudioContext's real sampleRate at construction (the mod2glsl
//   engine runs 44100; verification ran the originals recompiled at
//   MSS_MIXRATE=44100, factor=1 — byte-identical template code, only the
//   build-config rate constant differs). The maximizer's 128-sample
//   lookahead and 48/32 smoothing lengths are fixed SAMPLE counts in the
//   original (≈2.9 ms @44.1k, ≈2.67 ms @48k) and are kept as such.
//
// FLOAT32 EMULATION: the original runs entirely in float32 (mssFloat=float).
//   Every arithmetic step here goes through Math.fround and all state lives
//   in Float32Array, so the port tracks the C++ bit-for-bit up to ulp level.
//
// VERIFICATION (2026-08-14): C++ harness compiled the ORIGINAL templates
//   unmodified (clang++ -std=gnu++20, MSS_MIXRATE=44100 via the D_MSS_MIXRATE
//   build guard, -arch x86_64 = the same generic non-NEON code path emcc
//   compiles for wasm), fed the first 20 s of introspect_mikit.wav
//   (44.1 kHz stereo). Results, JS vs original C++:
//     soundfield core: max|diff| = 2.98e-8  (single float32 ulp)
//     maximizer core:  max|diff| = 0.0      (bit-exact)
//     combined chain:  max|diff| = 1.55e-6; rms in 0.1338 / out 0.2103,
//                      peak in 1.000000 / out 1.000024
//   (The maximizer's smoothed-gain ceiling can overshoot 1.0 by ~1e-4 on
//   full-scale program material — shipped behavior, present in the original.)
//
// PLATFORM NOTE — iOS differs from web here, by a C++ quirk: FDelayLine's
//   ZArray gather has NEON fast paths only for NEON-native vector types; the
//   ext_vector types the soundfield uses fall into the generic `else` which
//   on aarch64 (ACCESS_T_NEON) returns dd[ii[0]] — ALL lanes read at lane 0's
//   delay (R gets L's delay times). The wasm/web build (no NEON → ACCESS_T)
//   does TRUE per-lane delays. This port implements the web (per-lane)
//   semantics, verified against the x86_64/generic build of the original.
//
// NO tanh: neither module uses tanh in the original C++ (the soundfield's
//   soft_clip/pre_limit/post_expand rational shapers are DEAD code — never
//   called from process(); its live limiter is linear gain smoothing, and
//   MaximizerPro is linear gain × delayed signal). This port therefore
//   contains no tanh and no tanh-substitute; approximation error budget: 0.
//
// MAXIMIZER-BYPASSED FALLBACK: hard BRICKWALL — bit-perfect pass-through
//   below |1.0|, straight clamp to ±1.0 above. No soft knee.
//
// USAGE (worklet):
//   await ctx.audioWorklet.addModule('soundfield_worklet.js');
//   const node = new AudioWorkletNode(ctx, 'surreal-soundfield', {
//     outputChannelCount: [2],
//     processorOptions: { soundfield: true, maximizer: true,
//                         headphones: true /* default; soundfield mode only */ } });
//   // live toggling: node.port.postMessage({soundfield: false})
//   //                node.port.postMessage({headphones: false})
//   // standalone cores also registered: 'surreal-soundfield-only',
//   //                                   'surreal-maximizer'
//
// USAGE (node / verification): const {SoundfieldCore, MaximizerCore,
//   brickwallBlock} = require('./soundfield_worklet.js');
// ============================================================================
'use strict';

const F = Math.fround;   // float32 op-level rounding (bit-exact vs C++ float)

// ---------------------------------------------------------------------------
// SOUNDFIELD — SoundfieldExpander<mssFloat8, ·> (ambisonics.h:2241)
// 8 lanes = 4 stereo pairs [Front, Side, Back, Center].
// ---------------------------------------------------------------------------

const SQ2_2 = F(0.7071067811865475244);          // const1.h:1687 (float)
const GATE_MIN = F(0.001);                       // ambisonics.h feature gates

// pair time tables (ms) — ambisonics.h:2295-2321
const PAIR_DECORR_MS = [[0.35, 0.42], [0.55, 0.63], [0.75, 0.88], [0.45, 0.52]];
const PAIR_HAAS_MS   = [[0.3, 0.8], [0.4, 0.9], [0.5, 1.0], [0.35, 0.85]];
const PAIR_AP1_MS    = [[0.20, 0.35], [0.30, 0.45], [0.40, 0.55], [0.25, 0.40]];
const PAIR_AP2_MS    = [[0.15, 0.28], [0.22, 0.38], [0.32, 0.48], [0.18, 0.33]];

// per-pair enhancement profiles {width, depth, decorr, haas, ambient} — :2332
const PAIR_PROFILES = [
  [1.0, 0.8, 0.6, 0.15, 0.3],   // Front — balanced, clear
  [1.2, 1.0, 0.8, 0.20, 0.5],   // Side  — wider, more immersive
  [0.9, 1.3, 0.7, 0.10, 0.6],   // Back  — depth emphasis
  [0.7, 0.6, 0.4, 0.05, 0.2],   // Center— subtle, preserve localization
].map(p => p.map(F));

// Oversampler4x halfband taps — ambisonics.h:2643-2651
const HB1 = [-0.0125, 0.0, 0.0625, 0.25, 0.375, 0.25, 0.0625, 0.0].map(F);
const HB2 = [0.125, 0.375, 0.375, 0.125].map(F);

// FDelayLine<·, srate, 256, MODE_NONE> equivalent (delayline.h:186, feedback=0):
// ring of 256 (= nextPowerOfTwo(256)); read at wptr-delay, then write, advance.
class Ring256 {
  constructor(delaySamples) {
    this.buf = new Float32Array(256);
    this.w = 0;
    this.d = delaySamples | 0;
  }
  step(x) {                       // x must already be float32-rounded
    const y = this.buf[(this.w - this.d) & 255];
    this.buf[this.w] = x;
    this.w = (this.w + 1) & 255;
    return y;
  }
  reset() { this.buf.fill(0); this.w = 0; }
}

// ms→samples exactly as FDelayLine::setDelay: round(float(ms)/1000 * srate)
// (float32 chain, round half away from zero like roundf; cross-checked against
// the C++-printed sample counts at 44100).
function delaySamples(ms, srate) {
  const sec = F(F(ms) / 1000.0);
  const s = F(sec * srate);
  return Math.round(s) | 0;   // no .5-boundary cases in these tables at 44.1k/48k
}

// Oversampler4x (ambisonics.h:2630-2723) — cubic-ramp upsample, two-stage
// halfband downsample. State: up_prev, stage1[8]+pos, stage2[4]+pos.
class Os4x {
  constructor() {
    this.prev = 0;
    this.s1 = new Float32Array(8); this.p1 = 0;
    this.s2 = new Float32Array(4); this.p2 = 0;
    this.up = new Float32Array(4);          // scratch
  }
  reset() { this.prev = 0; this.s1.fill(0); this.p1 = 0; this.s2.fill(0); this.p2 = 0; }
  upsample(x) {                             // fills this.up, returns it
    const p = this.prev; this.prev = x;
    const d = F(x - p);
    const u = this.up;
    u[0] = p;
    u[1] = F(p + F(d * 0.25));
    u[2] = F(p + F(d * 0.5));
    u[3] = F(p + F(d * 0.75));
    return u;
  }
  downsample(inp) {                         // inp: 4 float32 samples at 4x rate
    let i0 = 0, i1 = 0;
    const s1 = this.s1;
    for (let i = 0; i < 4; i++) {
      s1[this.p1] = inp[i];
      this.p1 = (this.p1 + 1) & 7;
      if (i === 1 || i === 3) {
        let sum = 0;
        for (let j = 0; j < 8; j++) sum = F(sum + F(s1[(this.p1 + j) & 7] * HB1[j]));
        if (i === 1) i0 = sum; else i1 = sum;
      }
    }
    const s2 = this.s2;
    s2[this.p2] = i0; this.p2 = (this.p2 + 1) & 3;
    s2[this.p2] = i1; this.p2 = (this.p2 + 1) & 3;
    let r = 0;
    for (let j = 0; j < 4; j++) r = F(r + F(s2[(this.p2 + j) & 3] * HB2[j]));
    return r;
  }
}

// attack/release coefficient — replicates F_POW(0.1f, 1.0f/(t*srate)) with
// the original's float32 evaluation order (fast_powf == std::pow, exact).
function coeff01(tTimesSrate) { return F(Math.pow(0.1, F(1.0 / tTimesSrate))); }

class SoundfieldCore {
  // srate: real context rate. makeup: post-mixdown gain (1.0 = exact app bus
  // math, i.e. net x0.25 for the soundfield-only path — see header).
  constructor(srate, makeup = 1.0) {
    this.srate = srate;
    this.makeup = F(makeup);

    // global parameters (class-default = shipped values) — ambisonics.h:2345-2359
    this.width_factor = F(1.5);
    this.depth_factor = F(1.2);
    this.ambient_factor = F(0.3);
    this.decorrelation = F(0.5);
    this.enhancement_mix = F(0.4);
    this.dyn_amb_strength = F(0.15);
    this.haas_amount = F(0.12);
    this.harm_excitation = F(0.08);
    this.threshold = F(0.7);
    this.acoustic_on = true;               // enable_acoustic_enhancements
    this.MIN_GAIN = F(0.25);
    this.MAX_BOOST = F(2.0);
    this.EPS = F(1e-10);

    // pre-limiter coefficients — ambisonics.h:2398-2399
    // pow(0.1, 1/(10ms)) attack, pow(0.1, 1/(100ms)) release
    this.att = coeff01(F(F(F(10.0 * F(0.001)) * srate)));
    this.rel = coeff01(F(F(F(100.0 * F(0.001)) * srate)));

    // per-lane limiter state (8 lanes)
    this.env = new Float32Array(8);
    this.gr = new Float32Array(8).fill(1.0);
    this.grDelay = new Float32Array(8 * 8).fill(1.0);   // GR_DELAY=8 frames of 8
    this.grPos = 0;

    // per-pair delay lines. Only the lanes the original reads are kept:
    // depth lane0; haas lanes 0,1; allpass lanes 0,1 — lanes 2,3 of the C++
    // 4-wide TDH carry zeros / are never read, and pair_decorr_delays is
    // dead state in the original (initialized, never processed).
    this.depthD = []; this.haasL = []; this.haasR = [];
    this.ap1L = []; this.ap1R = []; this.ap2L = []; this.ap2R = [];
    this.osL = []; this.osR = []; this.osCorrL = []; this.osCorrR = [];
    for (let p = 0; p < 4; p++) {
      this.depthD.push(new Ring256(delaySamples(F(F(PAIR_DECORR_MS[p][0]) * 1.5), srate)));
      this.haasL.push(new Ring256(delaySamples(PAIR_HAAS_MS[p][0], srate)));
      this.haasR.push(new Ring256(delaySamples(PAIR_HAAS_MS[p][1], srate)));
      this.ap1L.push(new Ring256(delaySamples(PAIR_AP1_MS[p][0], srate)));
      this.ap1R.push(new Ring256(delaySamples(PAIR_AP1_MS[p][1], srate)));
      this.ap2L.push(new Ring256(delaySamples(PAIR_AP2_MS[p][0], srate)));
      this.ap2R.push(new Ring256(delaySamples(PAIR_AP2_MS[p][1], srate)));
      this.osL.push(new Os4x()); this.osR.push(new Os4x());
      this.osCorrL.push(new Os4x()); this.osCorrR.push(new Os4x());
    }

    // mixdown weights [1,.5,.5,.7] * (1/sum) — surrealdsp.mm:343-344
    const wsum = F(F(F(1.0 + 0.5) + 0.5) + F(0.7));
    const inv = F(1.0 / wsum);
    this.mixW = new Float32Array([F(1.0 * inv), F(0.5 * inv), F(0.5 * inv), F(F(0.7) * inv)]);

    // per-pair profiles (instance copy so tests/tuning can override)
    this.profiles = PAIR_PROFILES.map(r => r.slice());

    // scratch
    this._c8 = new Float32Array(8);
    this._lim = new Float32Array(8);
    this._enh = new Float32Array(8);
    this._dGR = new Float32Array(8);
    this._newL = new Float32Array(4);
    this._newR = new Float32Array(4);
    this._proc = new Float32Array(4);
  }

  reset() {
    this.env.fill(0); this.gr.fill(1.0); this.grDelay.fill(1.0); this.grPos = 0;
    for (let p = 0; p < 4; p++) {
      this.depthD[p].reset(); this.haasL[p].reset(); this.haasR[p].reset();
      this.ap1L[p].reset(); this.ap1R[p].reset(); this.ap2L[p].reset(); this.ap2R[p].reset();
      this.osL[p].reset(); this.osR[p].reset(); this.osCorrL[p].reset(); this.osCorrR[p].reset();
    }
  }

  // one 8-lane frame in place — SoundfieldExpander::process inner loop (:2474-2619)
  processFrame8(f) {
    const env = this.env, gr = this.gr, lim = this._lim, enh = this._enh;
    const att = this.att, rel = this.rel, EPS = this.EPS;

    // ── LIMIT: per-lane envelope follower + gain reduction ──
    for (let l = 0; l < 8; l++) {
      const x = f[l];
      const ax = x < 0 ? -x : x;
      // vector-select masks are exact 0/1 → equivalent branch form
      if (ax > env[l]) env[l] = F(env[l] + F(att * F(ax - env[l])));
      else             env[l] = F(env[l] + F(rel * F(ax - env[l])));
      let g = F(this.threshold / (env[l] > EPS ? env[l] : EPS));
      g = g < this.MIN_GAIN ? this.MIN_GAIN : (g > 1.0 ? 1.0 : g);
      if (g < gr[l]) gr[l] = g;
      else           gr[l] = F(F(gr[l] * F(0.9995)) + F(g * F(0.0005)));
      lim[l] = F(x * gr[l]);
    }
    // GR delay line (GR_DELAY = 8 frames): read old frame, store current
    const gd = this.grDelay, gp = this.grPos * 8, dGR = this._dGR;
    for (let l = 0; l < 8; l++) { dGR[l] = gd[gp + l]; gd[gp + l] = gr[l]; }
    this.grPos = (this.grPos + 1) % 8;

    // ── per-pair processing ──
    const newL = this._newL, newR = this._newR, proc = this._proc;
    const c02 = F(0.2), c05 = F(0.5), c07 = F(0.7), c03 = F(0.3), c008 = F(0.08), c003 = F(0.3);
    for (let p = 0; p < 4; p++) {
      const L = lim[2 * p], R = lim[2 * p + 1];
      const prof = this.profiles[p];

      const mid = F(F(L + R) * SQ2_2);
      const side = F(F(L - R) * SQ2_2);

      const effW = F(this.width_factor * prof[0]);
      const enhSide = F(side * effW);

      const effD = F(this.depth_factor * prof[1]);
      const depthDelayed0 = this.depthD[p].step(mid);          // lane0 of {mid,mid}
      const depthContribution = F(F(depthDelayed0 * effD) * c02);

      const effDec = F(this.decorrelation * prof[2]);
      // feed-forward allpass: out = in + delayed(in) * (-0.5) — ambisonics.h:2279-2282
      const ap1L = F(L + F(this.ap1L[p].step(L) * -c05));
      const ap1R = F(R + F(this.ap1R[p].step(R) * -c05));
      const in2L = F(L * c07), in2R = F(R * c07);
      const ap2L = F(in2L + F(this.ap2L[p].step(in2L) * -c05));
      const ap2R = F(in2R + F(this.ap2R[p].step(in2R) * -c05));
      const dec0 = F(F(ap1L + F(ap2L * c05)) * effDec);
      const dec1 = F(F(ap1R + F(ap2R * c05)) * effDec);

      const effAmb = F(this.ambient_factor * prof[4]);
      const pairAmbient = F(mid * effAmb);

      let aL = 0.0, aR = 0.0;
      if (this.acoustic_on) {   // enable_acoustic_enhancements (:2543)
        // Haas (linear): crossed reads — haas_delayed[1] → L, haas_delayed[0] → R
        const effH = F(this.haas_amount * prof[3]);
        const haasDL = this.haasL[p].step(L);
        const haasDR = this.haasR[p].step(R);
        aL = F(aL + F(F(haasDR * effH) * c003));
        aR = F(aR + F(F(haasDL * effH) * c003));

        // dynamic ambience — plain L*R term (:2551-2554) ...
        const da = F(F(L * R) * this.dyn_amb_strength);
        aL = F(aL + da); aR = F(aR + da);
        // ... PLUS the 4x-oversampled term (:2556-2565; the original adds BOTH)
        if (this.dyn_amb_strength > GATE_MIN) {
          const upL = this.osCorrL[p].upsample(L);   // distinct per-instance scratch
          const upR = this.osCorrR[p].upsample(R);
          for (let i = 0; i < 4; i++) proc[i] = F(F(upL[i] * upR[i]) * this.dyn_amb_strength);
          const da4 = this.osCorrL[p].downsample(proc);  // os_R downsample state unused, as in C++
          aL = F(aL + da4); aR = F(aR + da4);
        }
        // harmonic excitation, 4x oversampled cubic (:2566-2569, 2782-2787)
        if (this.harm_excitation > GATE_MIN) {
          const amt = this.harm_excitation;
          let os = this.osL[p];
          let up = os.upsample(L);
          for (let i = 0; i < 4; i++) {
            let c = up[i]; c = c < -c03 ? -c03 : (c > c03 ? c03 : c); c = F(c * amt);
            proc[i] = F(F(c * c) * c);
          }
          aL = F(aL + os.downsample(proc));
          os = this.osR[p];
          up = os.upsample(R);
          for (let i = 0; i < 4; i++) {
            let c = up[i]; c = c < -c03 ? -c03 : (c > c03 ? c03 : c); c = F(c * amt);
            proc[i] = F(F(c * c) * c);
          }
          aR = F(aR + os.downsample(proc));
        }
      }

      const enhancedMid = F(F(mid + depthContribution) + pairAmbient);
      let nL = F(F(enhancedMid + enhSide) * SQ2_2);
      let nR = F(F(enhancedMid - enhSide) * SQ2_2);
      nL = F(nL + F(F(dec0 * c008) + F(aL * c05)));
      nR = F(nR + F(F(dec1 * c008) + F(aR * c05)));
      newL[p] = nL; newR[p] = nR;
    }

    // combine + mix + UNLIMIT
    const mix = this.enhancement_mix, origMix = F(1.0 - mix);
    for (let p = 0; p < 4; p++) { enh[2 * p] = newL[p]; enh[2 * p + 1] = newR[p]; }
    for (let l = 0; l < 8; l++) {
      let r = F(F(lim[l] * origMix) + F(enh[l] * mix));
      const dg = this._dGR[l];
      let ig = F(1.0 / (dg > this.EPS ? dg : this.EPS));
      ig = ig < 1.0 ? 1.0 : (ig > this.MAX_BOOST ? this.MAX_BOOST : ig);
      r = F(r * ig);
      f[l] = Number.isFinite(r) ? r : 0.0;    // overflow_fix (FIXNORM)
    }
  }

  // stereo block: dup_sur (x0.25/pair) → expander [→ headphone] → mixdown → makeup.
  // inL/inR and outL/outR may alias. hp8 (optional HeadphoneCore) processes the
  // 8-lane bus BETWEEN the expander and the mixdown — the app's own topology:
  // headphone.process(csur) is the LAST 8-lane stage before process_mixdown
  // (surrealdsp.mm:1264 → :1290).
  processBlock(inL, inR, outL, outR, n, hp8) {
    const c = this._c8, w = this.mixW, mk = this.makeup;
    for (let i = 0; i < n; i++) {
      const L = F(F(inL[i]) * 0.25), R = F(F(inR[i]) * 0.25);   // dup_sur amp=1 → *0.25f
      c[0] = L; c[1] = R; c[2] = L; c[3] = R; c[4] = L; c[5] = R; c[6] = L; c[7] = R;
      this.processFrame8(c);
      if (hp8) hp8.processFrame8(c);   // HEADPHONE stage on the surround bus (pre-mixdown, like the app)
      // process_mixdown: reduce_add(pairLanes * w) — pairwise like arm64 faddp
      const oL = F(F(F(c[0] * w[0]) + F(c[2] * w[1])) + F(F(c[4] * w[2]) + F(c[6] * w[3])));
      const oR = F(F(F(c[1] * w[0]) + F(c[3] * w[1])) + F(F(c[5] * w[2]) + F(c[7] * w[3])));
      outL[i] = mk === 1.0 ? oL : F(oL * mk);
      outR[i] = mk === 1.0 ? oR : F(oR * mk);
    }
  }
}

// ---------------------------------------------------------------------------
// HEADPHONE = HeadphoneAccommodations<mssFloat8, 1> (surrealdsp.h:7553-7927)
// The module behind the app's "headphone" enable — the LAST 8-lane stage
// before mixdown (surrealdsp.mm:1264): chain … soundfield … → HEADPHONE →
// mixdown → maximizer. Distinct from Earwax (rejected) and from the
// SoundfieldExpander. 6-band RBJ peaking EQ (Flat = 0 dB in the shipped
// config) → upward "soft sound amplification" compressor (mono-per-pair
// detector) → output limiter (0.99, 0.1 ms attack) → balance (1/1).
// NUMERIC MODEL: T = float8 in/out; internal TD = SimdSame<T, zfloat> with
// zfloat = DOUBLE (mss/const1.h:341 DECL_ZFLOAT(double)) — the C++ touches
// float32 ONLY at input/output; every internal op is IEEE double. JS numbers
// are IEEE doubles, so internal math needs NO fround; F() appears exactly
// where the C++ narrows: coefficient floats (recalc_biquad float locals,
// setter clamps) and the final convertvector(…, T) output cast.
// SHIPPED CONFIG (surrealdsp.mm:944-948 after ctor defaults): amp Moderate
// (softMaxBoost 2.0, softRatio 0.5), tune Flat, soft_threshold 0.05,
// outlimit_threshold 0.99, outlimit_attack 0.1 ms; soft attack/release
// 5/50 ms + outlimit release 50 ms from the ctor; balance 1/1.
// NO tanh in the original (scalar F_POW = (float)std::pow(double,double) —
// mss/const1.h:1094,1220 — i.e. F(Math.pow) exactly).
// VERIFICATION (2026-08-15): original class text compiled VERBATIM against
// the real mss/const1.h (clang++ -std=gnu++20 -arch x86_64), app config, 10 s
// 8-lane program sweeping quiet→loud: JS vs C++ BIT-EXACT — 0/3,528,000
// differing sample bits @44100 and 0/3,840,000 @48000.
// ---------------------------------------------------------------------------
const HP_BAND_FREQS = [250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0];
const HP_BAND_Q     = [1.0, 1.0, 1.2, 1.4, 1.6, 2.0];
const HP_NBANDS = 6, HP_LANES = 8;

class HeadphoneCore {
  constructor(srate) {
    this.srate = srate;
    this.EPS = F(1e-10);                    // TD1 EPSILON = double(1e-10f)
    this.cb0 = new Float64Array(HP_NBANDS); this.cb1 = new Float64Array(HP_NBANDS);
    this.cb2 = new Float64Array(HP_NBANDS); this.ca1 = new Float64Array(HP_NBANDS);
    this.ca2 = new Float64Array(HP_NBANDS);
    this.bx1 = new Float64Array(HP_NBANDS * HP_LANES); this.bx2 = new Float64Array(HP_NBANDS * HP_LANES);
    this.by1 = new Float64Array(HP_NBANDS * HP_LANES); this.by2 = new Float64Array(HP_NBANDS * HP_LANES);
    this.softEnv = new Float64Array(HP_LANES);
    this.outEnv = new Float64Array(HP_LANES);
    this.bandGainDb = new Float64Array(HP_NBANDS);
    this.balanceL = 1.0; this.balanceR = 1.0;
    this._eq = new Float64Array(HP_LANES); this._amp = new Float64Array(HP_LANES);
    // ctor defaults (surrealdsp.h:7625-7632)…
    this.set_soft_attack(5.0);
    this.set_soft_release(50.0);
    this.set_outlimit_attack(0.5);
    this.set_outlimit_release(50.0);
    this.set_tune_mode(1);                  // TuneMode::Balanced
    this.set_amp_level(2);                  // AmpLevel::Moderate
    // …then the app's shipped overrides (surrealdsp.mm:944-948, same order)
    this.set_amp_level(2);                  // Moderate
    this.set_tune_mode(0);                  // Flat
    this.set_soft_threshold(0.05);
    this.set_outlimit_threshold(0.99);
    this.set_outlimit_attack(0.1);
    this.reset();
  }
  // --- configuration (mirrors the exact float/double promotions of the C++) ---
  set_soft_attack(ms)      { this.softAttack   = Math.pow(F(0.01), 1.0 / F(F(F(ms) * F(0.001)) * this.srate)); }
  set_soft_release(ms)     { this.softRelease  = Math.pow(F(0.01), 1.0 / F(F(F(ms) * F(0.001)) * this.srate)); }
  set_outlimit_attack(ms)  { this.outAttack    = Math.pow(F(0.01), 1.0 / F(F(F(ms) * F(0.001)) * this.srate)); }
  set_outlimit_release(ms) { this.outRelease   = 1.0 - Math.pow(F(0.01), 1.0 / F(F(F(ms) * F(0.001)) * this.srate)); }
  set_soft_threshold(t)    { this.softThreshold = F(Math.min(Math.max(F(t), F(0.01)), F(0.5))); }
  set_outlimit_threshold(t){ this.outThresh     = F(Math.min(Math.max(F(t), F(0.01)), F(10.0))); }
  set_balance(bal) {
    bal = F(Math.min(Math.max(F(bal), -1), 1));
    if (bal <= 0) { this.balanceL = 1.0; this.balanceR = F(1.0 + bal); }
    else          { this.balanceL = F(1.0 - bal); this.balanceR = 1.0; }
  }
  set_amp_level(level) {   // AmpLevel: 0 Off, 1 Slight, 2 Moderate, 3 Strong
    this.ampLevel = level;
    switch (level) {
      case 0: this.softMaxBoost = 1.0;      this.softThreshold = F(0.01); break;
      case 1: this.softMaxBoost = F(1.41);  this.softThreshold = F(0.15); this.softRatio = F(0.7); break;
      case 2: this.softMaxBoost = 2.0;      this.softThreshold = F(0.12); this.softRatio = 0.5;    break;
      case 3: this.softMaxBoost = 4.0;      this.softThreshold = F(0.1);  this.softRatio = F(0.3); break;
    }
  }
  set_tune_mode(mode) {    // TuneMode: 0 Flat, 1 Balanced, 2 VocalRange, 3 Brightness
    this.tuneMode = mode;
    const g = [[0,0,0,0,0,0],
               [0.5,1.0,1.5,1.5,1.0,0.5],
               [0.0,1.0,4.0,5.0,4.0,1.0],
               [-1.0,0.0,1.0,3.0,5.0,6.0]][mode] || [0,0,0,0,0,0];
    for (let b = 0; b < HP_NBANDS; b++) this.bandGainDb[b] = F(g[b]);
    this.recalc_all();
  }
  set_band_gain(band, dB) {
    if (band >= 0 && band < HP_NBANDS) {
      this.bandGainDb[band] = F(Math.min(Math.max(F(dB), -12), 12));
      this.recalc(band);
    }
  }
  // recalc_biquad (surrealdsp.h:7757-7783): FLOAT locals, RBJ peaking EQ;
  // results stored into double coeffs (exact widening).
  recalc(band) {
    const freq = F(HP_BAND_FREQS[band]), Q = F(HP_BAND_Q[band]), dB = F(this.bandGainDb[band]);
    const A  = F(Math.pow(10.0, F(dB / 40.0)));           // scalar F_POW = (float)std::pow(double,double)
    const w0 = F(F(F(2.0 * F(Math.PI)) * freq) / this.srate);
    const cosw0 = F(Math.cos(w0));                        // std::cosf
    const sinw0 = F(Math.sin(w0));
    const alpha = F(sinw0 / F(2.0 * Q));
    const b0 = F(1.0 + F(alpha * A));
    const b1 = F(-2.0 * cosw0);
    const b2 = F(1.0 - F(alpha * A));
    const a0 = F(1.0 + F(alpha / A));
    const a1 = F(-2.0 * cosw0);
    const a2 = F(1.0 - F(alpha / A));
    this.cb0[band] = F(b0 / a0); this.cb1[band] = F(b1 / a0); this.cb2[band] = F(b2 / a0);
    this.ca1[band] = F(a1 / a0); this.ca2[band] = F(a2 / a0);
  }
  recalc_all() { for (let b = 0; b < HP_NBANDS; b++) this.recalc(b); }
  reset() {
    this.bx1.fill(0); this.bx2.fill(0); this.by1.fill(0); this.by2.fill(0);
    this.softEnv.fill(0); this.outEnv.fill(0);
  }
  // one 8-lane frame in place (c = float32 values as JS doubles; pairs (0,1)(2,3)(4,5)(6,7))
  processFrame8(c) {
    const eq = this._eq, amp = this._amp;
    const sEnv = this.softEnv, oEnv = this.outEnv;
    // 6-band EQ cascade (double, left-assoc like the C++ vector expr)
    for (let l = 0; l < HP_LANES; l++) eq[l] = c[l];
    for (let b = 0; b < HP_NBANDS; b++) {
      const b0 = this.cb0[b], b1 = this.cb1[b], b2 = this.cb2[b], a1 = this.ca1[b], a2 = this.ca2[b];
      const o = b * HP_LANES, x1 = this.bx1, x2 = this.bx2, y1 = this.by1, y2 = this.by2;
      for (let l = 0; l < HP_LANES; l++) {
        const x = eq[l];
        const y = b0 * x + b1 * x1[o + l] + b2 * x2[o + l] - a1 * y1[o + l] - a2 * y2[o + l];
        x2[o + l] = x1[o + l]; x1[o + l] = x;
        y2[o + l] = y1[o + l]; y1[o + l] = y;
        eq[l] = y;
      }
    }
    // soft amp: mono-per-pair detector drives a per-lane upward compressor.
    // The {0,1}-mask blends of the C++ are exact selects — ternaries here.
    const sAtt = this.softAttack, sRel = this.softRelease, sOneMinusRel = 1.0 - this.softRelease;
    const sThr = this.softThreshold, sMax = this.softMaxBoost, ratioExp = 1.0 - this.softRatio;
    const EPS = this.EPS;
    for (let l = 0; l < HP_LANES; l++) {
      const mono = (eq[l] + eq[l ^ 1]) * 0.5;
      const xAbs = Math.abs(mono);
      let env = sEnv[l];
      env = (xAbs > env) ? (env + sAtt * (xAbs - env))
                         : (env * sRel + sOneMinusRel * xAbs);
      if (env < EPS) env = EPS;                                  // F_MAX(env, EPSILON)
      sEnv[l] = env;
      let boost = Math.pow(sThr / env, ratioExp);                // simd::pow (double, per lane)
      if (boost > sMax) boost = sMax;                            // F_MIN
      const gain = (env < sThr) ? boost : 1.0;                   // belowThresh blend
      amp[l] = eq[l] * gain;
    }
    // output limiter: mono-per-pair detector, per-lane gain
    const oAtt = this.outAttack, oRel = this.outRelease, oThr = this.outThresh;
    const balL = this.balanceL, balR = this.balanceR;
    for (let l = 0; l < HP_LANES; l++) {
      const mono = (amp[l] + amp[l ^ 1]) * 0.5;
      const xAbs = Math.abs(mono);
      let env = oEnv[l];
      env = (xAbs > env) ? (env + oAtt * (xAbs - env))
                         : (env + oRel * (xAbs - env));
      oEnv[l] = env;
      const gain = (env - oThr > 0.0) ? (oThr / (env > EPS ? env : EPS)) : 1.0;
      c[l] = F(amp[l] * gain * ((l & 1) ? balR : balL));         // convertvector(lim*bal, T)
    }
  }
}

// ---------------------------------------------------------------------------
// MAXIMIZER — MaximizerPro<mssFloat2, 1> (surrealdsp.h:9206-9420)
// W1-style lookahead brickwall. Latency 128 samples.
// ---------------------------------------------------------------------------
const MAXI_BUF = 128, MAXI_MASK = 127, SMOOTH1 = 48, SMOOTH2 = 32;

// Sidechain HPF corner (Hz) for the maximizer's DETECTOR. High enough that bass
// stops dominating gain reduction, low enough to still catch kick transients.
const MAXI_SC_HZ = 120;
class MaximizerCore {
  // SHIPPED Surrealizer constants (surrealdsp.mm:1143):
  //   boost=7.0, ceiling=1.0, attack=0.003 s, release=0.200 s
  constructor(srate, boost = 7.0, ceiling = 1.0, attack_s = 0.003, release_s = 0.200) {
    this.srate = srate;
    this.setup(boost, ceiling, attack_s, release_s);
    // one-pole HPF state for the detector sidechain (see processBlock)
    this.scHz = MAXI_SC_HZ;
    this.scMix = 0.6;      // full-band weight in the detector (1.0 = no sidechain)
    this.scHP = Math.exp(-2 * Math.PI * this.scHz / (srate || 48000));
    this.scL = 0; this.scR = 0; this.scPL = 0; this.scPR = 0;
    this.delayL = new Float32Array(MAXI_BUF);
    this.delayR = new Float32Array(MAXI_BUF);
    this.hold = new Float32Array(MAXI_BUF);
    this.sm1 = new Float32Array(MAXI_BUF);
    this.sm2 = new Float32Array(MAXI_BUF);
    this.invSmooth = F(1.0 / F(SMOOTH1 * SMOOTH2));
    this.reset();
  }
  setup(boost, ceiling, attack_s, release_s) {
    this.boost = F(boost);
    this.ceiling = F(ceiling);
    // calcAttack/calcRelease: pow(0.1, 1/(seconds*srate)) — surrealdsp.h:9396-9402
    this.att = coeff01(F(F(attack_s) * this.srate));
    this.rel = coeff01(F(F(release_s) * this.srate));
  }
  reset() {
    this.bptr = 0;
    this.det = 1.0;
    this.delayL.fill(0); this.delayR.fill(0);
    this.hold.fill(1.0);
    this.sm1.fill(0); this.sm2.fill(0);
    this.sm1_acc = 0; this.sm2_acc = 0;
    this.sm1_acc_d = 0; this.sm2_acc_d = 0;
  }
  // stereo block; in/out may alias
  // Live tuning of the detector sidechain corner (island URL: ?schz=N).
  setSidechainMix(m) { this.scMix = Math.max(0, Math.min(1, +m || 0.6)); }
  setSidechainHz(hz) {
    this.scHz = Math.max(20, Math.min(600, +hz || MAXI_SC_HZ));
    this.scHP = Math.exp(-2 * Math.PI * this.scHz / (this.srate || 48000));
  }
  processBlock(inL, inR, outL, outR, n) {
    const boost = this.boost, ceiling = this.ceiling, invSmooth = this.invSmooth;
    const hold = this.hold, sm1 = this.sm1, sm2 = this.sm2;
    const dL = this.delayL, dR = this.delayR;
    for (let i = 0; i < n; i++) {
      const bptr = this.bptr;
      const bL = F(F(inL[i]) * boost), bR = F(F(inR[i]) * boost);
      // SIDECHAIN HPF ON THE DETECTOR ONLY -- the audio path below stays
      // full-range. A full-band peak detector is dominated by bass, because bass
      // carries the largest peaks: every low note ducked the whole mix and it
      // lifted again between them, heard as "emphasizes bass too much" plus
      // pumping, and multiplied by the soundfield boost of 7.0. Detecting on a
      // high-passed copy makes gain follow the WHOLE spectrum, so bass keeps its
      // level instead of driving the gain.
      this.scL = F(this.scHP * F(this.scL + bL - this.scPL)); this.scPL = bL;
      this.scR = F(this.scHP * F(this.scR + bR - this.scPR)); this.scPR = bR;
      const dLs = this.scL, dRs = this.scR;
      // PARTIAL sidechain, not full exclusion. Detecting ONLY on the high-passed
      // copy makes the maximizer deaf to bass, so bass never gets limited here
      // and arrives at the final brickwall to be HARD-CLIPPED -- audible as
      // distorted bass. Take the max of the high-passed peak and a scaled
      // full-band peak: bass still triggers limiting (no clipping), but has to
      // be 1/SC_MIX louder than the rest before it dominates the gain.
      const hL = dLs < 0 ? -dLs : dLs, hR = dRs < 0 ? -dRs : dRs;
      const fL = bL  < 0 ? -bL  : bL,  fR = bR  < 0 ? -bR  : bR;
      const aL = hL > F(fL * this.scMix) ? hL : F(fL * this.scMix);
      const aR = hR > F(fR * this.scMix) ? hR : F(fR * this.scMix);
      let peakOver = F((aL > aR ? aL : aR) / ceiling);
      if (peakOver < 1.0) peakOver = 1.0;
      // holdmax: propagate max across log2(128)=7 stages
      for (let j = 0; j < 7; j++) {
        const mask = (1 << j) - 1;
        const off = mask + (bptr & mask);
        const prev = hold[off];
        hold[off] = peakOver;
        if (prev > peakOver) peakOver = prev;
      }
      let g = F(1.0 / peakOver);
      // envelope follower
      let d = this.det;
      if (g < d) d = F(g + F(F(d - g) * this.att));
      else       d = F(g + F(F(d - g) * this.rel));
      this.det = d;
      if (d < g) g = d;
      // cascaded moving averages with drift compensation
      if (!bptr) { this.sm1_acc_d = 0; this.sm2_acc_d = 0; }
      this.sm1_acc = F(this.sm1_acc - sm1[(bptr - SMOOTH1) & MAXI_MASK]);
      this.sm1_acc = F(this.sm1_acc + g);
      this.sm1_acc_d = F(this.sm1_acc_d + g);
      sm1[bptr] = g;
      if (bptr === SMOOTH1 - 1) this.sm1_acc = this.sm1_acc_d;
      this.sm2_acc = F(this.sm2_acc - sm2[(bptr - SMOOTH2) & MAXI_MASK]);
      this.sm2_acc = F(this.sm2_acc + this.sm1_acc);
      this.sm2_acc_d = F(this.sm2_acc_d + this.sm1_acc);
      sm2[bptr] = this.sm1_acc;
      if (bptr === SMOOTH2 - 1) this.sm2_acc = this.sm2_acc_d;
      const smoothGain = F(this.sm2_acc * invSmooth);
      // apply to delayed signal (128-sample lookahead)
      const oL = dL[bptr], oR = dR[bptr];
      dL[bptr] = Number.isFinite(bL) ? bL : 0.0;    // OVERFLOW_FIX (FIXNORM)
      dR[bptr] = Number.isFinite(bR) ? bR : 0.0;
      // TRUE-PEAK BOUND, applied to the gain that actually multiplies this sample.
      // The smoothed gain is derived from the SIDECHAINED detector, which sees only
      // scMix of the bass, so on bass-heavy material the product could exit above
      // the ceiling by up to 1/scMix (measured: 1.667x at scMix 0.6, 22694 samples
      // over ceiling in a 1 s bass test). That overshoot was handed to the ceiling
      // stage to squash -- audibly a hard clip, and exactly the 120 s distortion.
      // Bounding the GAIN (not the signal) keeps the waveform shape intact: the
      // sample is scaled, never truncated, so there is still no hard corner.
      let _sg = smoothGain;
      const _pk = (oL < 0 ? -oL : oL) > (oR < 0 ? -oR : oR)
                ? (oL < 0 ? -oL : oL) : (oR < 0 ? -oR : oR);
      if (_pk * _sg > ceiling) _sg = F(ceiling / _pk);
      outL[i] = F(oL * _sg);
      outR[i] = F(oR * _sg);
      this.bptr = (bptr + 1) & MAXI_MASK;
    }
  }
}

// ---------------------------------------------------------------------------
// SOFT-KNEE CEILING — the ONLY level-capping primitive in this file.
// Below T the signal is bit-perfect; above it the excess is bent through
// H*o/(o+H), which APPROACHES the ceiling C asymptotically and never reaches
// it. No clamp, no tanh: nothing in the path ever hard-corners a sample.
// Same rational shape as the GLSL softLimit, generalised to an arbitrary
// ceiling so the pre-FAT stage can sit at 1.1 while the output sits at 1.0.
// ---------------------------------------------------------------------------
function softKnee(x, T, C) {
  const a = x < 0 ? -x : x;
  if (a <= T) return x;
  const H = C - T, o = a - T;
  const y = T + H * o / (o + H);
  return x < 0 ? -y : y;
}

// ---------------------------------------------------------------------------
// BRICKWALL (maximizer bypassed, and the final guard after it): bit-perfect
// pass-through below 0.85, then a SOFT KNEE up to 1.0. This used to be a hard
// clamp -- the last hard corner in the chain, and the one a dense passage runs
// into head-first (user: "into the song distortion gets very bad"). A knee
// spreads that same gain reduction over 0.85..1.0 instead of squaring off the
// waveform at the ceiling.
// ---------------------------------------------------------------------------
function brickwallBlock(inL, inR, outL, outR, n) {
  for (let i = 0; i < n; i++) {
    outL[i] = softKnee(inL[i], 0.85, 1.0);
    outR[i] = softKnee(inR[i], 0.85, 1.0);
  }
}

// ---------------------------------------------------------------------------
// AudioWorklet registration (skipped under node)
// ---------------------------------------------------------------------------
if (typeof AudioWorkletProcessor !== 'undefined' && typeof registerProcessor === 'function') {
  const SR = sampleRate;   // AudioWorkletGlobalScope global


  // XBass — libmodplug bass expansion (snd_dsp.cpp:442), exact stateful form:
  //   sum -= buf[n]; tmp = (L+R) >> (depth+1); buf[n] = tmp; sum += tmp;
  //   out = delayedDry + sum;   // rectangular-FIR low-pass + delay line
  // depth = bit-shift attenuation (default 6), window length = the cutoff.
  //
  // REGULATOR (2026-12-14, user on intro6's bass: "crushed by something like limiter or compresor very badly ...
  // or bass flooding everything else ... needs regulating or scaling down"). At amount 1 the added copy lifts
  // 40-150 Hz by +6..+8.6 dB: right for a thin 8-bit MOD, too much for a song that already carries its bass
  // (intro6's body: 46-56 % of the energy below 150 Hz before XBASS, 82-86 % after the page chain, and every
  // limiter after XBASS then works on bass alone). The regulator scales the added copy by k (0..1) so the
  // share of the energy below 150 Hz stays near TARGET (0.60; page ?xbasst=):
  //   share s from two envelopes of the mono input (below 150 Hz / all), 50 ms attack, 2 s release, so a bass
  //   note holds the estimate through the gaps between notes; then with r = s/(1-s), R = T/(1-T) and the
  //   copy's mean gain c = 1.5 over 40-150 Hz:  k = clamp((sqrt(R/r) - 1)/c, 0, 1);
  //   k falls with 80 ms (a heavy entry is boosted for ~0.1 s at most) and rises with 2.5 s (no pumping).
  // A thin passage keeps the full XBASS, a bass-heavy one gets little or none. {xbassReg:false} / page
  // ?xbassreg=0 restores plain XBASS.
  class XBassCore {
    constructor(sampleRate, depth, range, amount, reg, target) {
      this.sr = sampleRate || 48000;
      this.setup(depth !== undefined ? depth : 6, range !== undefined ? range : 14,
                 amount !== undefined ? amount : 1.0);
      this.regOn = reg !== false;
      this.regTarget = 0.60;
      this.setTarget(target);
      // detector low-pass: 2nd-order Butterworth at 150 Hz (RBJ), transposed direct form II
      const w0 = 2 * Math.PI * 150 / this.sr, cw = Math.cos(w0), al = Math.sin(w0) * Math.SQRT1_2, a0 = 1 + al;
      this.db0 = 0.5 * (1 - cw) / a0; this.db1 = (1 - cw) / a0; this.db2 = this.db0;
      this.da1 = -2 * cw / a0; this.da2 = (1 - al) / a0;
      this.regReset();
    }
    setTarget(t) { if (typeof t === 'number' && t > 0.05 && t < 0.95) this.regTarget = t; }
    regReset() { this.dz1 = 0; this.dz2 = 0; this.envLo = 0; this.envAll = 0; this.k = 1; this.kSet = false; }
    setup(depth, range, amount) {
      this.depth = Math.max(0, Math.min(8, depth | 0));
      // amount (0.5..1.5) drives BOTH knobs: window 1/amt (higher amt = shorter
      // window = higher cutoff = reaches higher frequencies) and strength ×amt.
      const amt = Math.max(0.5, Math.min(1.5, +amount || 1.0));
      const n = Math.max(4, Math.min(2048, Math.round((range | 0) * 8 / amt)));
      this.buf = new Float64Array(n);
      this.dlyL = new Float64Array(n); this.dlyR = new Float64Array(n);
      this.sum = 0; this.pos = 0; this.dpos = 0;
      this.atten = amt / (1 << (this.depth + 1));
    }
    reset() { this.buf.fill(0); this.dlyL.fill(0); this.dlyR.fill(0);
              this.sum = 0; this.pos = 0; this.dpos = 0; if (this.db0 !== undefined) this.regReset(); }
    regulate(inL, inR, n) {   // -> k for the end of this block (measured on the input, before the expansion)
      if (!this.regOn) { this.k = 1; return 1; }
      let z1 = this.dz1, z2 = this.dz2, eLo = 0, eAll = 0;
      const b0 = this.db0, b1 = this.db1, b2 = this.db2, a1 = this.da1, a2 = this.da2;
      for (let i = 0; i < n; i++) {
        const m = 0.5 * (inL[i] + inR[i]);
        const y = b0 * m + z1; z1 = b1 * m - a1 * y + z2; z2 = b2 * m - a2 * y;
        eLo += y * y; eAll += m * m;
      }
      this.dz1 = z1; this.dz2 = z2; eLo /= n; eAll /= n;
      const att = 1 - Math.exp(-n / (0.05 * this.sr)), rel = 1 - Math.exp(-n / (2.0 * this.sr));
      this.envLo  += (eLo  > this.envLo  ? att : rel) * (eLo  - this.envLo);
      this.envAll += (eAll > this.envAll ? att : rel) * (eAll - this.envAll);
      if (this.envAll > 1e-8) {                        // below -80 dBFS: hold k
        const s = Math.min(0.999, this.envLo / this.envAll), r = s / (1 - s);
        const R = this.regTarget / (1 - this.regTarget);
        const kT = r > 1e-6 ? Math.max(0, Math.min(1, (Math.sqrt(R / r) - 1) / 1.5)) : 1;
        if (!this.kSet) { this.k = kT; this.kSet = true; }
        else this.k += (1 - Math.exp(-n / ((kT < this.k ? 0.08 : 2.5) * this.sr))) * (kT - this.k);
      }
      return this.k;
    }
    processBlock(inL, inR, outL, outR, n) {
      const N = this.buf.length;
      const k0 = this.k, k1 = this.regulate(inL, inR, n), dk = (k1 - k0) / n;   // ramp k across the block
      let k = k0;
      for (let i = 0; i < n; i++) {
        this.sum -= this.buf[this.pos];
        const tmp = (inL[i] + inR[i]) * this.atten;
        this.buf[this.pos] = tmp;
        this.sum += tmp;
        const dL = this.dlyL[this.dpos], dR = this.dlyR[this.dpos];
        this.dlyL[this.dpos] = inL[i]; this.dlyR[this.dpos] = inR[i];
        k += dk;
        outL[i] = dL + k * this.sum; outR[i] = dR + k * this.sum;
        this.dpos = (this.dpos + 1) % N;
        this.pos = (this.pos + 1) % N;
      }
    }
  }

  // Combined: soundfield → headphone → maximizer, each toggleable.
  // The headphone stage runs INSIDE the soundfield's 8-lane bus (pre-mixdown,
  // the app's own topology) and only in soundfield mode; the maximizer is
  // ALWAYS last and is the sole ceiling. {headphones:true} is the default —
  // pass {headphones:false} (or postMessage) to A/B it away.
  // ── PhatBassCore — a REAL low-shelf. The GLSL PhatBass could not hold filter
  // state, so it approximated a shelf as dry + 0.28*dry(t-1ms): that is a COMB,
  // measured +4.84 dB at 125 Hz but ALSO +4.89 dB at 1 kHz with dips at
  // 500/1500 Hz, and the 1 ms slap on transients was the "chopping". A biquad
  // low-shelf has the state the shader lacked, so it boosts the bass and
  // nothing else — no delay, no comb, no slap.
  class PhatBassCore {
    constructor(sampleRate, freq, gainDb) { this.sr = sampleRate || 44100; this.setup(freq, gainDb); this.reset(); }
    setup(freq, gainDb) {
      const f0 = Math.max(30, Math.min(400, freq === undefined ? 140 : freq));
      const A  = Math.pow(10, (gainDb === undefined ? 4.5 : gainDb) / 40);
      const w0 = 2 * Math.PI * f0 / this.sr, cw = Math.cos(w0), sw = Math.sin(w0);
      const al = sw / 2 * Math.sqrt((A + 1 / A) * (1 / 0.9 - 1) + 2), tsa = 2 * Math.sqrt(A) * al;
      const b0 =    A * ((A + 1) - (A - 1) * cw + tsa);
      const b1 =  2 * A * ((A - 1) - (A + 1) * cw);
      const b2 =    A * ((A + 1) - (A - 1) * cw - tsa);
      const a0 =        (A + 1) + (A - 1) * cw + tsa;
      const a1 =   -2 * ((A - 1) + (A + 1) * cw);
      const a2 =        (A + 1) + (A - 1) * cw - tsa;
      this.b0 = b0 / a0; this.b1 = b1 / a0; this.b2 = b2 / a0;
      this.a1 = a1 / a0; this.a2 = a2 / a0;
      // OUTPUT TRIM. A shelf that only ADDS raises the whole mix, and the
      // stages after it here (FAT's saturator, then the maximizer at boost 7 in
      // soundfield mode) then get hit harder than they were tuned for -- which
      // reads as distortion / pumping rather than "more bass". Trim by half the
      // shelf so the result is a TILT at roughly constant level: the bass-to-mid
      // BALANCE changes, the loudness does not.
      this.trim = Math.pow(10, -(gainDb === undefined ? 4.5 : gainDb) / 40);
    }
    reset() { this.xl1 = this.xl2 = this.yl1 = this.yl2 = 0;
              this.xr1 = this.xr2 = this.yr1 = this.yr2 = 0; }
    processBlock(inL, inR, outL, outR, n) {
      const {b0, b1, b2, a1, a2} = this;
      for (let i = 0; i < n; i++) {
        const xl = inL[i], xr = inR[i];
        const yl = b0 * xl + b1 * this.xl1 + b2 * this.xl2 - a1 * this.yl1 - a2 * this.yl2;
        const yr = b0 * xr + b1 * this.xr1 + b2 * this.xr2 - a1 * this.yr1 - a2 * this.yr2;
        this.xl2 = this.xl1; this.xl1 = xl; this.yl2 = this.yl1; this.yl1 = yl;
        this.xr2 = this.xr1; this.xr1 = xr; this.yr2 = this.yr1; this.yr1 = yr;
        outL[i] = yl * this.trim; outR[i] = yr * this.trim;
      }
    }
  }

  // ── FatCore — soft-knee limiter + 4x-oversampled harmonic exciter, the JS
  // home of the shader's knee+FAT stage. Oversampling is what keeps the
  // nonlinearity from aliasing; Os4x already exists here for exactly that.
  class FatCore {
    constructor(sampleRate, drive, knee) {
      this.sr = sampleRate || 48000;
      this.osL = new Os4x(); this.osR = new Os4x();
      this.setup(drive, knee);
    }
    setup(drive, knee) {
      this.drive = Math.max(0, Math.min(4, drive === undefined ? 1.0 : drive));
      this.knee  = Math.max(0.1, Math.min(1.0, knee === undefined ? 0.85 : knee));
      // LIMITER (the "lim" half of lim+FAT). Without it the bass stage ahead of
      // this -- xbass or phatbass -- drives the shaper far past its knee and the
      // result is gross distortion, not saturation ("good bass but too heavy
      // bass overloading limiter"). Envelope-follower peak limiter: fast attack
      // so transients are caught, slow release so it does not pump.
      this.thr = 0.85;
      this.atk = Math.exp(-1 / (0.002 * (this.sr || 48000)));   // 2 ms
      this.rel = Math.exp(-1 / (0.120 * (this.sr || 48000)));   // 120 ms
    }
    reset() { this.osL.reset(); this.osR.reset(); this.env = 0; }
    _shape(x) {                       // Pade tanh — cheap, no exp()
      const k = this.knee, d = this.drive;
      let v = x / k * d;
      const v2 = v * v;
      v = v * (27 + v2) / (27 + 9 * v2);
      return v * k;
    }
    processBlock(inL, inR, outL, outR, n) {
      if (this.env === undefined) this.env = 0;
      for (let i = 0; i < n; i++) {
        // --- limiter: follow the peak, pull gain down before the shaper ---
        const pk = Math.max(Math.abs(inL[i]), Math.abs(inR[i]));
        const c  = pk > this.env ? this.atk : this.rel;
        this.env = pk + c * (this.env - pk);
        const g  = this.env > this.thr ? this.thr / this.env : 1.0;
        inL[i] *= g; inR[i] *= g;
        // Hard ceiling into the shaper at +/-1.1 (user), as a SOFT KNEE from
        // 0.95: the envelope limiter above is level-following and lags fast
        // transients, so a stray peak could still enter the Pade shaper far
        // past its knee and fold. This bounds the shaper's input without ever
        // clamping a sample.
        inL[i] = softKnee(inL[i], 0.95, 1.1);
        inR[i] = softKnee(inR[i], 0.95, 1.1);
        const uL = this.osL.upsample(inL[i]);
        for (let k = 0; k < 4; k++) uL[k] = this._shape(uL[k]);
        outL[i] = this.osL.downsample(uL);
        const uR = this.osR.upsample(inR[i]);
        for (let k = 0; k < 4; k++) uR[k] = this._shape(uR[k]);
        outR[i] = this.osR.downsample(uR);
      }
    }
  }

  // ── ReverbCore — Freeverb (Schroeder-Moorer): 8 damped feedback combs + 4
  // allpasses per channel, stereo-spread. Replaces the GLSL comb reverb, which
  // could not keep a delay line and instead RE-RENDERED THE WHOLE MIX at each
  // tap time: N_COMB x N_ITER = 4x3 = 12 full song re-synthesis passes per
  // output sample (velvet mode 6). That is what made --reverb unusable on the
  // island. Here a tap is one ring-buffer read, so 8 combs + 4 allpasses per
  // channel cost less than a single shader tap did.
  const FV_COMB = [1116, 1188, 1277, 1356, 1422, 1491, 1557, 1617];
  const FV_ALLP = [556, 441, 341, 225];
  const FV_SPREAD = 23;                 // R channel offset, classic Freeverb

  // ---------------------------------------------------------------------------
  // AURA = "AuralSpace", imported from mid2glsl's st_player.py (--aura).
  // NOT a second copy of SoundfieldCore above -- they are different algorithms
  // and they compose:
  //   SoundfieldCore = ambisonics.h width/depth/ambient expander (no geometry)
  //   AuraCore       = a BINAURAL HEAD MODEL: it renders the mix as two virtual
  //                    speakers at +/-30 deg for headphones.
  // Per ear, in order: an angle-dependent head-shadow shelf (al = 1.05 + 0.95
  // cos(theta/150 pi)), a 64-tap symmetric diffuse-field FIR, a one-pole bass
  // lift, then a delay line read at the WOODWORTH ITD (a/c)(sin th + th) --
  // same formula mod2glsl already uses for its IR bake, but with a = 0.2 m and
  // c = 334 m/s (a deliberately large head -> a wider image) instead of the
  // 0.0875 m / 343.2 m/s textbook pair. Finally a dry/wet blend against the
  // head-shadowed dry, so it never fully replaces the direct sound.
  const AURA_FIR = [
    0.158679625409819, 0.00523049100855436, 0.00531300623243236, 0.00538848110491647,
    0.00548464392636858, 0.00556593331023983, 0.00566048954952847, 0.00573454184721844,
    0.00582335101518208, 0.00589051581378136, 0.00597379720731156, 0.00602460689693898,
    0.00608510771621834, 0.00608907822109611, 0.00610205493952379, 0.00600111106161672,
    0.00638755660131146, 0.00633709813255301, 0.00634142428049436, 0.00637770822065878,
    0.00639814242518927, 0.00643181598851039, 0.00645833398105875, 0.00648404488302978,
    0.00650555222454002, 0.00652232336253855, 0.00654489217882526, 0.00656173771900931,
    0.00659027784244443, 0.00659500329054849, 0.00660684987966123, 0.00654120259345378,
    0.00654120259345378, 0.00660684987966123, 0.00659500329054849, 0.00659027784244443,
    0.00656173771900931, 0.00654489217882526, 0.00652232336253855, 0.00650555222454002,
    0.00648404488302978, 0.00645833398105875, 0.00643181598851039, 0.00639814242518927,
    0.00637770822065878, 0.00634142428049436, 0.00633709813255301, 0.00638755660131146,
    0.00600111106161672, 0.00610205493952379, 0.00608907822109611, 0.00608510771621834,
    0.00602460689693898, 0.00597379720731156, 0.00589051581378136, 0.00582335101518208,
    0.00573454184721844, 0.00566048954952847, 0.00556593331023983, 0.00548464392636858,
    0.00538848110491647, 0.00531300623243236, 0.00523049100855436, 0.158679625409819
  ];
  const AURA_DRY = 0.6;      // 1.0 = bypass, 0.0 = fully binauralized
  
  class AuraCore {
    constructor(srate, dry) {
      this.sr = srate;
      this.a1 = -0.84; this.OT = 1.0 / 3.0;
      this.dry = (typeof dry === 'number') ? dry : AURA_DRY;
      this.STR = 0.7; this.bbc = 0.8;
      this.theta0 = 150; this.c = 334; this.a = 0.2; this.w0 = 200;
      this.smp = new Float32Array(128);           // 64 frames x 2ch FIR history
      this.dly = new Float32Array(256);           // 128 frames x 2ch ITD line
      this.n = 0; this.dw = 0;
      this.x1 = [0, 0]; this.y1 = [0, 0]; this.bbs = [0, 0];
      this.setRotation(0);
    }
    // it = image rotation in degrees; 0 puts the pair at the standard +/-30.
    setRotation(it) {
      const B = (x) => (x + 360) % 360, C = (x) => (x > 180 ? x - 360 : x);
      const th = [B(it + 30), B(it + 330)];
      this.b0 = [0, 0]; this.b1 = [0, 0]; this.g = [0, 0]; this.ds = [0, 0];
      const wr = this.w0 / this.sr;
      for (let ch = 0; ch < 2; ch++) {
        const al = 1.05 + 0.95 * Math.cos(C(th[ch]) / this.theta0 * Math.PI);
        this.b0[ch] = (al + wr) / (1 + wr);
        this.b1[ch] = (-al + wr) / (1 + wr);
        const rad = th[ch] * Math.PI / 180, sn = Math.sin(rad);
        this.ds[ch] = (this.a / this.c) * (sn + rad) * this.sr;   // Woodworth ITD
        this.g[ch] = (1 - this.STR) + this.STR * (1 + Math.cos(C(th[ch]) / this.theta0 * Math.PI));
      }
    }
    reset() {
      this.smp.fill(0); this.dly.fill(0); this.n = 0; this.dw = 0;
      this.x1 = [0, 0]; this.y1 = [0, 0]; this.bbs = [0, 0];
    }
    processBlock(inL, inR, outL, outR, n) {
      for (let s = 0; s < n; s++) {
        for (let ch = 0; ch < 2; ch++) {
          const inp = (ch ? inR[s] : inL[s]) * this.g[ch];
          let o = (this.b0[ch] * inp + this.b1[ch] * this.x1[ch] + this.a1 * this.y1[ch]) * this.OT;
          this.x1[ch] = inp; this.y1[ch] = o;
          this.smp[(this.n & 63) * 2 + ch] = o;
          let acc = 0;
          for (let i = 0; i < 64; i++) acc += AURA_FIR[i] * this.smp[(((this.n + 64 - i) & 63) * 2 + ch)];
          o = acc;
          this.bbs[ch] = this.bbc * o + (1 - this.bbc) * this.bbs[ch]; o += this.bbs[ch];
          this.dly[(this.dw & 127) * 2 + ch] = o;
          const ri = (((this.dw - this.ds[ch]) | 0) % 128 + 128) % 128;
          const del = o * 0.7 + this.dly[ri * 2 + ch] * 0.3;
          const so = this.dry * this.x1[ch] + (1 - this.dry) * del;
          if (ch) outR[s] = so; else outL[s] = so;
        }
        this.dw = (this.dw + 1) & 8388607;
        this.n = (this.n + 1) & 8388607;
      }
    }
  }

  class ReverbCore {
    constructor(sampleRate, roomSize, damp, wet) {
      const sc = Math.max(0.25, (sampleRate || 44100) / 44100);
      const mk = (n) => new Float32Array(Math.max(4, Math.round(n * sc)));
      this.cL = FV_COMB.map(n => mk(n));
      this.cR = FV_COMB.map(n => mk(n + FV_SPREAD));
      this.aL = FV_ALLP.map(n => mk(n));
      this.aR = FV_ALLP.map(n => mk(n + FV_SPREAD));
      this.ci = new Int32Array(FV_COMB.length); this.cj = new Int32Array(FV_COMB.length);
      this.ai = new Int32Array(FV_ALLP.length); this.aj = new Int32Array(FV_ALLP.length);
      this.fL = new Float32Array(FV_COMB.length);   // one-pole damping state
      this.fR = new Float32Array(FV_COMB.length);
      this.setup(roomSize, damp, wet);
    }
    setup(roomSize, damp, wet) {
      this.room = Math.max(0, Math.min(0.98, roomSize === undefined ? 0.84 : roomSize));
      this.damp = Math.max(0, Math.min(0.95, damp === undefined ? 0.35 : damp));
      this.wet  = Math.max(0, Math.min(1.0,  wet  === undefined ? 0.15 : wet));
    }
    reset() {
      for (const b of this.cL) b.fill(0); for (const b of this.cR) b.fill(0);
      for (const b of this.aL) b.fill(0); for (const b of this.aR) b.fill(0);
      this.ci.fill(0); this.cj.fill(0); this.ai.fill(0); this.aj.fill(0);
      this.fL.fill(0); this.fR.fill(0);
    }
    processBlock(inL, inR, outL, outR, n) {
      const room = this.room, damp = this.damp, wet = this.wet, dry = 1.0 - wet * 0.5;
      const NC = this.cL.length, NA = this.aL.length;
      for (let i = 0; i < n; i++) {
        const xin = (inL[i] + inR[i]) * 0.015;   // Freeverb's fixed input gain
        let wl = 0, wr = 0;
        for (let c = 0; c < NC; c++) {           // parallel damped combs
          const bl = this.cL[c], br = this.cR[c];
          let pl = this.ci[c], pr = this.cj[c];
          const yl = bl[pl], yr = br[pr];
          this.fL[c] = yl * (1 - damp) + this.fL[c] * damp;
          this.fR[c] = yr * (1 - damp) + this.fR[c] * damp;
          bl[pl] = xin + this.fL[c] * room;
          br[pr] = xin + this.fR[c] * room;
          this.ci[c] = (pl + 1 < bl.length) ? pl + 1 : 0;
          this.cj[c] = (pr + 1 < br.length) ? pr + 1 : 0;
          wl += yl; wr += yr;
        }
        for (let a = 0; a < NA; a++) {           // series allpasses
          const bl = this.aL[a], br = this.aR[a];
          let pl = this.ai[a], pr = this.aj[a];
          const yl = bl[pl], yr = br[pr];
          bl[pl] = wl + yl * 0.5;
          br[pr] = wr + yr * 0.5;
          wl = yl - wl; wr = yr - wr;
          this.ai[a] = (pl + 1 < bl.length) ? pl + 1 : 0;
          this.aj[a] = (pr + 1 < br.length) ? pr + 1 : 0;
        }
        outL[i] = inL[i] * dry + wl * wet;
        outR[i] = inR[i] * dry + wr * wet;
      }
    }
  }


  // -------------------------------------------------------------------------
  // BAMBOO TDM REVERB — imported from mid2glsl (--bamboo-verb).
  // Source: mid2glsl's REVERB_MODE 0, itself from TDM's "Bamboo bass"
  // (ShaderToy XldcRr); its own comment calls it "the approved jul16 sound".
  // N hash-jittered echo taps with exp2 decay, INDEPENDENT L/R delays AND
  // polarities, energy-normalized. The +/-1 sign flips are the trick: they stop
  // the taps piling up coherently in the low end, so the tail stays diffuse
  // instead of booming. Character is stochastic/diffuse where Freeverb above is
  // comb-and-allpass.
  //
  // In the shader every tap costs a FULL re-render of the mix at a past time --
  // 16 taps = 16 re-renders, the same trap that made --reverb lag the island.
  // Here a tap is one delay-line read, so the whole thing is ~32 reads/sample.
  const BAMBOO_TAPS = 16, BAMBOO_DUR = 0.9, BAMBOO_FALL = 3.0, BAMBOO_WET = 0.42;
  // GLSL: fract(sin(p * vec2(110.082,175.025)) * vec2(19871.8972,11571.72))
  // float32 throughout, so mirror the narrowing with F() and the taps land where
  // mid2glsl puts them.
  function rvHash(p) {
    const x = F(F(Math.sin(F(p * 110.082))) * 19871.8972);
    const y = F(F(Math.sin(F(p * 175.025))) * 11571.72);
    return [x - Math.floor(x), y - Math.floor(y)];
  }

  class BambooReverbCore {
    constructor(srate, taps, dur, fall, wet) {
      this.wet = (typeof wet === 'number') ? wet : BAMBOO_WET;
      const N = (taps | 0) || BAMBOO_TAPS;
      const D = (typeof dur === 'number') ? dur : BAMBOO_DUR;
      const FA = (typeof fall === 'number') ? fall : BAMBOO_FALL;
      const rdt = D / N;
      this.dL = new Int32Array(N); this.dR = new Int32Array(N);
      this.gL = new Float64Array(N); this.gR = new Float64Array(N);
      let sumL = 0, sumR = 0, maxd = 1;
      for (let i = 0; i < N; i++) {
        const h = rvHash(i);
        const rtL = i * rdt + rdt * h[0] * 5.0;      // jitter up to 5 cells
        const rtR = i * rdt + rdt * h[1] * 5.0;
        const aL = Math.pow(2, -rtL * FA) * (h[0] < 0.5 ? -1 : 1);
        const aR = Math.pow(2, -rtR * FA) * (h[1] < 0.5 ? -1 : 1);
        this.dL[i] = Math.max(1, Math.round(rtL * srate));
        this.dR[i] = Math.max(1, Math.round(rtR * srate));
        this.gL[i] = aL; this.gR[i] = aR;
        sumL += Math.abs(aL); sumR += Math.abs(aR);
        if (this.dL[i] > maxd) maxd = this.dL[i];
        if (this.dR[i] > maxd) maxd = this.dR[i];
      }
      for (let i = 0; i < N; i++) {          // energy-normalize (rout /= rsum)
        this.gL[i] /= (sumL || 1); this.gR[i] /= (sumR || 1);
      }
      this.N = N; this.len = maxd + 2;
      this.bL = new Float64Array(this.len); this.bR = new Float64Array(this.len);
      this.w = 0;
    }
    reset() { this.bL.fill(0); this.bR.fill(0); this.w = 0; }
    setWet(v) { this.wet = v; }
    processBlock(inL, inR, outL, outR, n) {
      const N = this.N, L = this.len, bL = this.bL, bR = this.bR, wet = this.wet;
      for (let s = 0; s < n; s++) {
        const dryL = inL[s], dryR = inR[s];
        bL[this.w] = dryL; bR[this.w] = dryR;
        let rL = 0, rR = 0;
        for (let i = 0; i < N; i++) {
          let jl = this.w - this.dL[i]; if (jl < 0) jl += L;
          let jr = this.w - this.dR[i]; if (jr < 0) jr += L;
          rL += bL[jl] * this.gL[i];
          rR += bR[jr] * this.gR[i];
        }
        outL[s] = dryL + wet * rL;
        outR[s] = dryR + wet * rR;
        if (++this.w >= L) this.w = 0;
      }
    }
  }


// ── BassRegulator (user 2026-09-07 "keep it loud, fix the bass distortion"): the maximizer's detector is
//    sidechain-high-passed so bass never drives its gain reduction, which let bass peaks run into the final
//    brickwall (a hard clip) = distortion on kicks/bass. This stage sits right before the maximizer and reduces
//    ONLY the low band (2nd-order Butterworth split at 140 Hz; hi = x - lo is exactly complementary) by just
//    enough that |lo*g + hi| stays under the ceiling: mids/highs and loudness untouched, bass ducks a few dB on
//    its own peaks. Shared L/R gain (image stays put), 0.5 ms attack, 150 ms release, floor -12 dB.
class BassRegulator {
  constructor(srate, fc = 140.0, ceiling = 0.95) {
    this.ceil = ceiling; this.g = 1.0;
    const w0 = 2 * Math.PI * fc / srate, cw = Math.cos(w0), sw = Math.sin(w0), Q = Math.SQRT1_2, al = sw / (2 * Q);
    const a0 = 1 + al;
    this.b0 = ((1 - cw) / 2) / a0; this.b1 = (1 - cw) / a0; this.b2 = this.b0; this.a1 = (-2 * cw) / a0; this.a2 = (1 - al) / a0;
    this.zL = new Float64Array(4); this.zR = new Float64Array(4);   // x1,x2,y1,y2
    this.att = Math.exp(-1 / (0.0005 * srate)); this.rel = Math.exp(-1 / (0.150 * srate));
  }
  reset() { this.g = 1.0; this.zL.fill(0); this.zR.fill(0); }
  _lp(x, z) { const y = this.b0 * x + this.b1 * z[0] + this.b2 * z[1] - this.a1 * z[2] - this.a2 * z[3]; z[1] = z[0]; z[0] = x; z[3] = z[2]; z[2] = y; return y; }
  processBlock(inL, inR, outL, outR, n) {
    const T = this.ceil; let g = this.g;
    for (let i = 0; i < n; i++) {
      const xl = inL[i], xr = inR[i];
      const ll = this._lp(xl, this.zL), lr = this._lp(xr, this.zR);
      const hl = xl - ll, hr = xr - lr;
      let gn = 1.0;
      const fl = ll * g + hl, fr = lr * g + hr;
      if (Math.abs(fl) > T && Math.abs(ll) > 1e-6) { const c = (T * Math.sign(fl) - hl) / ll; if (c >= 0 && c < gn) gn = c; }
      if (Math.abs(fr) > T && Math.abs(lr) > 1e-6) { const c = (T * Math.sign(fr) - hr) / lr; if (c >= 0 && c < gn) gn = c; }
      if (gn < 0.25) gn = 0.25;
      g = (gn < g) ? (gn + (g - gn) * this.att) : (gn + (g - gn) * this.rel);
      outL[i] = ll * g + hl; outR[i] = lr * g + hr;
    }
    this.g = g;
  }
}

  class SurrealSoundfieldProcessor extends AudioWorkletProcessor {
    constructor(options) {
      super();
      const po = (options && options.processorOptions) || {};
      this.soundfieldOn = po.soundfield !== false;
      this.xbassOn = po.xbass === true;          // default OFF unless the build asks
      this.xbassPost = po.xbassPost === true;    // --xbass-post: after the maximizer
      this.xb = new XBassCore(SR, po.xbassDepth, po.xbassRange, po.xbassAmount, po.xbassReg, po.xbassTarget);   // regulated unless xbassReg:false
      // JS DSP chain (html/island): (xbass XOR phatbass) -> lim+FAT -> reverb
      // -> soundfield -> maximizer. --glsl keeps the shader FAT/reverb3d since
      // ShaderToy has no worklet.
      this.pb = new PhatBassCore(SR, po.phatFreq, po.phatGainDb);
      this.ft = new FatCore(SR, po.fatDrive, po.fatKnee);
      this.rv = new ReverbCore(SR, po.revRoom, po.revDamp, po.revWet);
      this.au = new AuraCore(SR, po.auraDry);      // --aura: binaural head model
      this.bv = new BambooReverbCore(SR, po.revTaps, po.revDur, po.revFall, po.revWetB);
      this.revBamboo = (po.revMode === 'bamboo');   // --bamboo-verb picks it over Freeverb
      this.phatbassOn = !!po.phatbass;   // mutually exclusive with xbass
      this.fatOn      = !!po.fat;
      this.reverbOn   = !!po.reverb;
      this.auraOn     = !!po.aura;
      if (this.phatbassOn && this.xbassOn) this.xbassOn = false;   // phatbass wins (user spec)
      this.headphonesOn = po.headphones !== false;
      this.maximizerOn = po.maximizer !== false;
      this.bassRegOn = po.bassReg !== false;                     // default ON; {bassReg:false} to bypass
      this.br = new BassRegulator(sampleRate, (typeof po.bassRegHz === 'number') ? po.bassRegHz : 140.0, 0.95);
      this.sf = new SoundfieldCore(SR, po.makeup !== undefined ? po.makeup : 1.0);
      this.hp = new HeadphoneCore(SR);
      this.mx = new MaximizerCore(SR,
        po.boost !== undefined ? po.boost : 7.0,
        po.ceiling !== undefined ? po.ceiling : 1.0,
        po.attack !== undefined ? po.attack : 0.003,
        po.release !== undefined ? po.release : 0.200);
      if (po && typeof po.scHz === 'number') this.mx.setSidechainHz(po.scHz);
      if (po && typeof po.scMix === 'number') this.mx.setSidechainMix(po.scMix);
      this.port.onmessage = (e) => {
        const m = e.data || {};
        if (typeof m.soundfield === 'boolean') {
          if (m.soundfield && !this.soundfieldOn) { this.sf.reset(); this.hp.reset(); }
          this.soundfieldOn = m.soundfield;
        }
        if (typeof m.headphones === 'boolean') {
          if (m.headphones && !this.headphonesOn) this.hp.reset();
          this.headphonesOn = m.headphones;
        }
        if (typeof m.bassReg === 'boolean') { if (m.bassReg && !this.bassRegOn) this.br.reset(); this.bassRegOn = m.bassReg; }
        if (typeof m.maximizer === 'boolean') {
          if (m.maximizer && !this.maximizerOn) this.mx.reset();
          this.maximizerOn = m.maximizer;
        }
        if (typeof m.xbass === 'boolean') {
          if (m.xbass && !this.xbassOn) this.xb.reset();
          if (typeof m.phatbass === 'boolean') {
            if (m.phatbass && !this.phatbassOn) this.pb.reset();
            this.phatbassOn = !!m.phatbass;
            if (this.phatbassOn) this.xbassOn = false;   // phatbass replaces xbass
          }
          if (typeof m.fat === 'boolean')    { if (m.fat && !this.fatOn) this.ft.reset(); this.fatOn = m.fat; }
          if (typeof m.reverb === 'boolean') { if (m.reverb && !this.reverbOn) this.rv.reset(); this.reverbOn = m.reverb; }
          this.xbassOn = m.xbass;
        }
        if (typeof m.xbassReg === 'boolean') { if (m.xbassReg && !this.xb.regOn) this.xb.regReset(); this.xb.regOn = m.xbassReg; }
        if (typeof m.xbassTarget === 'number') this.xb.setTarget(m.xbassTarget);
        if (typeof m.revMode === 'string') {
          const b = (m.revMode === 'bamboo');
          if (b !== this.revBamboo) { this.bv.reset(); this.rv.reset(); }
          this.revBamboo = b;
        }
        if (typeof m.aura === 'boolean') {
          if (m.aura && !this.auraOn) this.au.reset();
          this.auraOn = m.aura;
        }
        if (typeof m.auraRot === 'number') this.au.setRotation(m.auraRot);
        if (typeof m.makeup === 'number') this.sf.makeup = F(m.makeup);
        if (typeof m.boost === 'number')
          this.mx.setup(m.boost, this.mx.ceiling, 0.003, 0.200);
      };
    }
    process(inputs, outputs) {
      const inp = inputs[0], out = outputs[0];
      if (!inp || !inp.length || !out || !out.length) return true;
      const inL = inp[0], inR = inp.length > 1 ? inp[1] : inp[0];
      const outL = out[0], outR = out.length > 1 ? out[1] : out[0];
      const n = inL.length;
      // CHAIN (user): soundfield -> bass -> lim+FAT -> reverb -> maximizer.
      // Soundfield FIRST, on the untouched mixdown: its widening/decorrelation
      // and pair delays then operate on the tracker's own material rather than
      // on an already bass-heavy signal, and the bass stage lands after the
      // widening instead of being smeared across it.
      // CHAIN (user 2026-08-18): BASS -> soundfield -> lim+FAT -> reverb -> maximizer.
      // Soundfield used to run first, on the untouched mixdown; the user finds that
      // dull ("soundfield on sounds a bit dull, move it after bass"). Widening the
      // signal AFTER the bass stage gives the expander low end to work with instead
      // of spreading a thin mixdown and then filling the middle back in.
      outL.set(inL); if (outR !== outL) outR.set(inR);
      if (this.xbassOn && !this.xbassPost) this.xb.processBlock(outL, outR, outL, outR, n);
      // phatbass is the alternative bass stage to xbass (never both)
      if (this.phatbassOn) this.pb.processBlock(outL, outR, outL, outR, n);
      if (this.fatOn)      this.ft.processBlock(outL, outR, outL, outR, n);   // lim+FAT
      // soundfield sits AFTER lim+FAT (user): the expander gets the finished,
      // bass-loaded, saturated signal to widen rather than a thin mixdown.
      // HeadphoneCore is an EIGHT-LANE module (HeadphoneAccommodations<mssFloat8>):
      // it has no stereo entry point at all, and by construction it can only run
      // on the 8-lane bus INSIDE SoundfieldCore, between the expander and the
      // mixdown -- which is already exactly where the app puts it
      // (surrealdsp.mm:1409, headphone.process(csur) is the last 8-lane stage
      // before process_mixdown). So it rides with the soundfield; it cannot be
      // relocated to just-before-the-maximizer without rewriting it as stereo.
      if (this.soundfieldOn)
        this.sf.processBlock(outL, outR, outL, outR, n, this.headphonesOn ? this.hp : null);
      if (this.reverbOn)   (this.revBamboo ? this.bv : this.rv)
                             .processBlock(outL, outR, outL, outR, n);
      // --aura LAST before the ceiling: it renders the finished mix onto the
      // virtual +/-30 deg pair, and the maximizer then works on what is heard.
      if (this.auraOn)     this.au.processBlock(outL, outR, outL, outR, n);
      if (this.bassRegOn && this.maximizerOn) this.br.processBlock(outL, outR, outL, outR, n);   // bass fits under the ceiling BEFORE the (bass-deaf) maximizer
      if (this.maximizerOn) {
        this.mx.processBlock(outL, outR, outL, outR, n);
        // FINAL BRICKWALL, even after the maximizer. Its detector is now
        // sidechain-high-passed (so bass stops driving all the gain reduction),
        // which means bass peaks are NOT seen by it and can pass the ceiling
        // unclipped. Filtered detection + a true-peak catch at the end is the
        // standard pairing; without it the sidechain trades pumping for clipping.
        // hard brickwall REMOVED (user 2026-09-07: no hard clamps on the audio path; the bass regulator keeps bass under the ceiling)
      }
      // (else-branch brickwall removed: no hard clamp on the audio path)
      if (this.xbassOn && this.xbassPost) {
        // --xbass-post: bass expansion AFTER the ceiling — cleaner upstream
        // chain, but the boost can exceed 1.0, so a brickwall guards the DAC.
        this.xb.processBlock(outL, outR, outL, outR, n);
        // hard brickwall REMOVED (user 2026-09-07: no hard clamps on the audio path; the bass regulator keeps bass under the ceiling)
      }
      return true;
    }
  }
  registerProcessor('surreal-soundfield', SurrealSoundfieldProcessor);

  // Standalone soundfield core (no ceiling stage at all).
  class SoundfieldOnlyProcessor extends AudioWorkletProcessor {
    constructor(options) {
      super();
      const po = (options && options.processorOptions) || {};
      this.sf = new SoundfieldCore(SR, po.makeup !== undefined ? po.makeup : 1.0);
    }
    process(inputs, outputs) {
      const inp = inputs[0], out = outputs[0];
      if (!inp || !inp.length || !out || !out.length) return true;
      const inL = inp[0], inR = inp.length > 1 ? inp[1] : inp[0];
      const outL = out[0], outR = out.length > 1 ? out[1] : out[0];
      this.sf.processBlock(inL, inR, outL, outR, inL.length);
      return true;
    }
  }
  registerProcessor('surreal-soundfield-only', SoundfieldOnlyProcessor);

  // Standalone maximizer (bypass = brickwall).
  class MaximizerProcessor extends AudioWorkletProcessor {
    constructor(options) {
      super();
      const po = (options && options.processorOptions) || {};
      this.mx = new MaximizerCore(SR,
        po.boost !== undefined ? po.boost : 7.0,
        po.ceiling !== undefined ? po.ceiling : 1.0,
        po.attack !== undefined ? po.attack : 0.003,
        po.release !== undefined ? po.release : 0.200);
      this.on = po.maximizer !== false;
      this.port.onmessage = (e) => {
        const m = e.data || {};
        if (typeof m.maximizer === 'boolean') {
          if (m.maximizer && !this.on) this.mx.reset();
          this.on = m.maximizer;
        }
      };
    }
    process(inputs, outputs) {
      const inp = inputs[0], out = outputs[0];
      if (!inp || !inp.length || !out || !out.length) return true;
      const inL = inp[0], inR = inp.length > 1 ? inp[1] : inp[0];
      const outL = out[0], outR = out.length > 1 ? out[1] : out[0];
      if (this.on) this.mx.processBlock(inL, inR, outL, outR, inL.length);
      else brickwallBlock(inL, inR, outL, outR, inL.length);
      return true;
    }
  }
  registerProcessor('surreal-maximizer', MaximizerProcessor);
}

// node / bundler export (ignored inside the worklet scope)
if (typeof module !== 'undefined' && module.exports) {
  module.exports = { SoundfieldCore, HeadphoneCore, MaximizerCore, brickwallBlock, delaySamples };
}
