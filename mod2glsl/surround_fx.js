// surround_fx.js - the page's headphone-FX chain on the 7.1 / 5.1 lanes of the REC tracks (mod2glsl, 2026-12-15).
//
// Why: the page plays its song through its own FX chain (the 'surreal-soundfield' AudioWorklet, by default in the
// 'soundfield' mode: XBASS -> lim+FAT -> soundfield + headphone -> reverb -> bass regulator -> maximizer, the drive
// picked from the song's first ~10 s). The REC 7.1 / 5.1 tracks were the dry render: measured on laser fear 6 dB
// quieter than the page (~LUFS), 5-10 dB less bass under 100 Hz, no reverb (user: "why it sounds so bad comparing to
// html that produces it"). This runs the same chain on the lanes at build time, with the page's own DSP classes
// (soundfield_worklet.js, loaded as is), stage for stage:
//   low-pass / mids bell   the page's _lpfChain (window.gLPF / gMIDS), per lane
//   XBASS                  the page's XBassCore on the lanes' stereo fold (regulator included); the added bass copy
//                          goes to C (x sqrt 2: C folds at 0.7071), every lane delayed like the dry
//   PhatBass               per pair (a plain low shelf)
//   lim + FAT              the page's limiter on the fold's peak, one gain for every lane; the page's soft knee and
//                          4x-oversampled shaper per lane, each at the level it has in the fold (C x 0.7071)
//   soundfield + headphone the page's SoundfieldCore + HeadphoneCore run on the fold; the gain it applies (its x0.25
//                          bus x makeup, the upward compressor, the enhancement's level) is followed (20 ms) and
//                          applied to every lane. Its widening is not copied: the lanes are the surround.
//   reverb                 the page's reverb on the fold; its tail goes to the side lanes (and a second, decorrelated
//                          one - comb lengths x1.1 - to the rear lanes, each -3 dB), the dry lanes x the page's dry gain
//   bass regulator         the page's, linked over all lanes (bass under 0.95 in every lane)
//   maximizer              the page's MaximizerPro, linked over all lanes (one gain, 128-sample look-ahead), every
//                          lane under the ceiling; the drive by the page's own rule (see firstPeak)
// The chain's latency is taken back out (the track stays on the page's raw timeline, as the REC cut expects) and the
// loop stays seamless: ~12 s of the loop's end run first to settle every state, the loop's start runs again at the end.
// Nothing here plays audio.
//
//   node surround_fx.js PAGE.html WORKLET IN.f32 OUT.f32 CH SR [MODE [START COUNT]]
//     WORKLET: soundfield_worklet.js, or 'page' = the copy the page embeds (_SF_SRC: exactly the code it runs)
//     IN.f32: the ring, interleaved float32 frames (CH = 8: L R C LFE Lrear Rrear Ls Rs; 6: L R C LFE Ls Rs)
//     OUT.f32: frames START .. START+COUNT-1 of the processed ring (default: all of it)
//     MODE: the page's FX mode, '-' = the page's MODE_DEFAULT; 0 = off (only the low-pass / bell)
//   Pieces (START / COUNT) can run in parallel: each settles on the 12 s in front of it, so they join seamlessly.
//   prints one JSON line: what it did
'use strict';
const fs = require('fs');
const vm = require('vm');

const [pageF, workletF, inF, outF, chS, srS, modeS, startS, countS] = process.argv.slice(2);
if (!srS) { console.error('usage: node surround_fx.js PAGE.html WORKLET|page IN.f32 OUT.f32 CH SR [MODE [START COUNT]]'); process.exit(2); }
const CH = +chS, SR = +srS;
if (CH !== 8 && CH !== 6) throw new Error('CH must be 8 (7.1) or 6 (5.1)');
const t0 = Date.now();

// ---- the page's build-time FX settings -------------------------------------------------------------------------
const html = fs.readFileSync(pageF, 'utf8');
const pick = (re, d) => { const m = html.match(re); return m ? m[1] : d; };
const flag = (k, d) => { const v = pick(new RegExp('\\b' + k + '=(true|false)\\b'), null); return v === null ? d : v === 'true'; };
const numv = (k, d) => { const v = pick(new RegExp('\\b' + k + '=(-?[0-9.]+)'), null); return v === null ? d : +v; };
const strv = (k, d) => pick(new RegExp('\\b' + k + '="([a-z]+)"'), d);
const MODE = (modeS !== undefined && modeS !== '-') ? +modeS : numv('MODE_DEFAULT', 0);
const S = {
  mode: MODE, gLPF: +pick(/window\.gLPF=([0-9.]+);/, 22050), gMIDS: +pick(/window\.gMIDS=(-?[0-9.]+);/, 0),
  xbass: flag('XBASS_ON', true), xbassAmt: numv('XBASS_AMT', 1.0), xbassPost: flag('XBASS_POST', false),
  phatbass: flag('JS_PHATBASS', false), fat: flag('JS_FAT', true), reverb: flag('JS_REVERB', true),
  revWet: numv('JS_REVWET', 0.15), revMode: strv('JS_REVMODE', 'freeverb'), aura: flag('JS_AURA', false),
  makeup: 2.5, xbassTarget: 0.6, scHz: 120, scMix: 0.6, attack: 0.003, release: 0.200,
  ceiling: Math.pow(10, -0.1 / 20),     // the track's ceiling: -0.1 dBFS (the page's is 1.0; the encoder wants room)
};
if (S.phatbass && S.xbass) S.xbass = false;          // the page: phatbass wins

// ---- the page's DSP classes (soundfield_worklet.js, unmodified; two lines appended to reach its classes) ---------
function pageWorklet() {                         // the page's _SF_SRC="..." string literal
  const m = html.match(/_SF_SRC="((?:[^"\\]|\\.)*)"/);
  if (!m) throw new Error(pageF + ': no embedded FX worklet (_SF_SRC)');
  return vm.runInNewContext('"' + m[1] + '"');
}
function loadCores() {
  let src = workletF === 'page' ? pageWorklet() : fs.readFileSync(workletF, 'utf8');
  const tag = "registerProcessor('surreal-soundfield'";
  const i = src.indexOf(tag);
  if (i < 0) throw new Error(workletF + ': no surreal-soundfield processor');
  src = src.slice(0, i) + 'globalThis.__in = { XBassCore, PhatBassCore, FatCore, ReverbCore, BambooReverbCore, BassRegulator };\n'
      + src.slice(i) + '\nglobalThis.__top = { SoundfieldCore, HeadphoneCore, MaximizerCore, Os4x, softKnee };\n';
  class AudioWorkletProcessor { constructor() { this.port = { postMessage() {}, onmessage: null }; } }
  const ctx = { sampleRate: SR, currentTime: 0, AudioWorkletProcessor, registerProcessor() {}, console, Math, Number,
                Float32Array, Float64Array, Int32Array, Uint8Array, Array, Object, Error, URLSearchParams: undefined };
  vm.createContext(ctx);
  vm.runInContext(src, ctx, { filename: 'soundfield_worklet.js' });
  return Object.assign({}, ctx.__in, ctx.__top);
}
const K = loadCores();

// ---- lanes ------------------------------------------------------------------------------------------------------
const C = 2, LFE = 3, SQ2 = Math.SQRT2, R2 = Math.SQRT1_2;
// the lanes' stereo fold, [to L, to R] per lane, as check_surr_sync.py folds a take: L = L + 0.7071 C + Lrear + Ls
const FOLD = CH === 8 ? [[1, 0], [0, 1], [R2, R2], [0, 0], [1, 0], [0, 1], [1, 0], [0, 1]]
                      : [[1, 0], [0, 1], [R2, R2], [0, 0], [1, 0], [0, 1]];
const SCALE = FOLD.map(f => (f[0] || f[1] || 1));      // a lane's level in the fold (C 0.7071, the rest 1)
const SIDE = CH === 8 ? [6, 7] : [4, 5], REAR = CH === 8 ? [4, 5] : null;

// ---- the ring: P frames; read with wrap ------------------------------------------------------------------------
const fdIn = fs.openSync(inF, 'r');
const P = fs.fstatSync(fdIn).size / (4 * CH);
if (P !== Math.floor(P) || P < 1024) throw new Error(inF + ': not a whole number of ' + CH + '-lane frames');
function readFrames(start, m, dst) {             // frames start .. start+m-1 (mod P) into dst (Float32Array m*CH)
  let got = 0;
  while (got < m) {
    const s = ((start + got) % P + P) % P, k = Math.min(m - got, P - s);
    const buf = Buffer.from(dst.buffer, dst.byteOffset + got * CH * 4, k * CH * 4);
    fs.readSync(fdIn, buf, 0, k * CH * 4, s * CH * 4);
    got += k;
  }
}

// The page decides its drive once (_autoBoost): peak x 0.25 makeup x drive <= 0.98 (capped), the peak taken every 4th
// sample over both channels of the stereo sound it has rendered by then. It renders max(2, ceil(10 s x rate / bs))
// blocks of bs = texdim^2 samples before it plays (_StreamSoundPrime; texdim 512 unless the page sets gSoundTexDim:
// 10.92 s at 48 kHz) and judges right then. Here: the lanes' stereo fold over that span - the fold stands in for the
// page's stereo mix. (2026-12-15: the loudest single lane over 8 s, used first, drove laser fear 2.0 dB under the page's
// pre-limiter level and intro6 4.0 dB over it - its voices are spread over the lanes; the fold: +0.05 / +0.8 dB.)
const TEXDIM = (+pick(/gSoundTexDim\s*=\s*([0-9]+)/, 0) | 0) || 512;
const PK_N = Math.min(P, Math.max(2, Math.ceil(10.0 * SR / (TEXDIM * TEXDIM))) * TEXDIM * TEXDIM);
function firstPeak() {
  const blk = 65536, b = new Float32Array(blk * CH);
  let pk = 0;
  for (let s = 0; s < PK_N; s += blk) {
    const m = Math.min(blk, PK_N - s); readFrames(s, m, b);
    for (let i = 0; i < m; i += 4) {
      let l = 0, r = 0;
      for (let c = 0; c < CH; c++) { const v = b[i * CH + c]; l += FOLD[c][0] * v; r += FOLD[c][1] * v; }
      const a = Math.max(Math.abs(l), Math.abs(r)); if (a > pk) pk = a;
    }
  }
  return pk;
}
const pkD = MODE ? (+process.env.SFX_PK8 > 0 ? +process.env.SFX_PK8 : firstPeak()) : 0;   // SFX_PK8: tests on a span
const pre = MODE === 2 ? 0.25 * S.makeup : 1.0, def = MODE === 2 ? 4.5 : 2.5;
const BOOST = MODE ? (pkD > 0 ? Math.max(1.0, Math.min(def, 0.98 / (pkD * pre))) : def) : 1.0;

// ---- stages ------------------------------------------------------------------------------------------------------
function biquad(c) { return { c, z: new Float64Array(2 * CH) }; }
function biqRun(q, lane, x) { const c = q.c, z = q.z, o = 2 * lane; const y = c.b0 * x + z[o]; z[o] = c.b1 * x - c.a1 * y + z[o + 1]; z[o + 1] = c.b2 * x - c.a2 * y; return y; }
function wa(type, f0, Q, gDb) {                    // Web Audio BiquadFilterNode coefficients (the spec's formulas)
  const w0 = 2 * Math.PI * f0 / SR, cw = Math.cos(w0), sw = Math.sin(w0);
  let b0, b1, b2, a0, a1, a2;
  if (type === 'lowpass') {                        // Q in dB for lowpass
    const al = sw / (2 * Math.pow(10, Q / 20));
    b0 = (1 - cw) / 2; b1 = 1 - cw; b2 = (1 - cw) / 2; a0 = 1 + al; a1 = -2 * cw; a2 = 1 - al;
  } else {                                         // peaking
    const A = Math.pow(10, gDb / 40), al = sw / (2 * Q);
    b0 = 1 + al * A; b1 = -2 * cw; b2 = 1 - al * A; a0 = 1 + al / A; a1 = -2 * cw; a2 = 1 - al / A;
  }
  return { b0: b0 / a0, b1: b1 / a0, b2: b2 / a0, a1: a1 / a0, a2: a2 / a0 };
}
const pre_f = [];
if (S.gLPF < 16000) { pre_f.push(biquad(wa('lowpass', S.gLPF, 0.54))); pre_f.push(biquad(wa('lowpass', S.gLPF, 1.31))); }
if (S.gMIDS) pre_f.push(biquad(wa('peaking', 900, 0.8, S.gMIDS)));

const W = MODE !== 0;
const SKIP = new Set((process.env.SFX_SKIP || '').split(',').filter(Boolean));   // tests / profiling only
// XBASS
const xb = (W && S.xbass && !SKIP.has('xb')) ? new K.XBassCore(SR, undefined, undefined, S.xbassAmt, true, S.xbassTarget) : null;
let xbSum = 0, xbPos = 0;
const XN = xb ? xb.buf.length : 0, xbBuf = new Float64Array(Math.max(1, XN));
const xbDly = []; let xbD = 0;
for (let c = 0; c < CH; c++) xbDly.push(new Float64Array(Math.max(1, XN)));
// PhatBass (pairs)
const pb = (W && S.phatbass) ? [0, 1, 2, 3].slice(0, CH / 2).map(() => new K.PhatBassCore(SR)) : null;
// lim + FAT
const ft = (W && S.fat && !SKIP.has('fat')) ? new K.FatCore(SR) : null;
const fos = ft ? FOLD.map(() => new K.Os4x()) : null;
let ftEnv = 0;
// soundfield + headphone (gain follower)
const sf = (MODE === 2 && !SKIP.has('sf')) ? new K.SoundfieldCore(SR, S.makeup) : null;
const hp = sf ? new K.HeadphoneCore(SR) : null;
const sfA = Math.exp(-1 / (0.020 * SR));
let sfEi = 0, sfEo = 0, sfG = pre;
// reverb
const rvDry = S.revMode === 'bamboo' ? 1.0 : 1.0 - S.revWet * 0.5;
const mkRv = (sr) => S.revMode === 'bamboo' ? new K.BambooReverbCore(sr) : new K.ReverbCore(sr, undefined, undefined, S.revWet);
const rvA = (W && S.reverb && !SKIP.has('rv')) ? mkRv(SR) : null, rvB = (rvA && REAR) ? mkRv(SR * 1.1) : null;
const rvTo = REAR ? R2 : 1.0;
// bass regulator (linked)
const brRef = (W && !SKIP.has('br')) ? new K.BassRegulator(SR, 140.0, 0.95) : null;
const brZ = new Float64Array(4 * CH); let brG = 1.0;
// maximizer (linked), the page's MaximizerCore constants
const mxRef = (W && !SKIP.has('mx')) ? new K.MaximizerCore(SR, BOOST, S.ceiling, S.attack, S.release) : null;
if (mxRef) { mxRef.setSidechainHz(S.scHz); mxRef.setSidechainMix(S.scMix); }
const MB = 128, MM = 127, SM1 = 48, SM2 = 32;
const mx = mxRef ? { d: FOLD.map(() => new Float64Array(MB)), sc: new Float64Array(CH), scP: new Float64Array(CH),
                     hold: new Float64Array(MB).fill(1), sm1: new Float64Array(MB), sm2: new Float64Array(MB),
                     a1: 0, a2: 0, a1d: 0, a2d: 0, det: 1.0, bptr: 0 } : null;
const xbPostN = (W && S.xbass && S.xbassPost);

// ---- latency: what the dry lanes are delayed by (XBASS window + the shaper's oversampler + the look-ahead) -------
function osLatency() {
  const o = new K.Os4x(); let best = 0, bi = 0;
  for (let i = 0; i < 64; i++) { const u = o.upsample(i === 0 ? 1 : 0); const y = Math.abs(o.downsample(u)); if (y > best) { best = y; bi = i; } }
  return bi;
}
const D = (xb && !S.xbassPost ? XN : 0) + (ft ? osLatency() : 0) + (mx ? MB : 0);

// ---- one block ---------------------------------------------------------------------------------------------------
const B = 128;
const lane = FOLD.map(() => new Float64Array(B));
const fL = new Float64Array(B), fR = new Float64Array(B), oL = new Float64Array(B), oR = new Float64Array(B);
const f32L = new Float32Array(B), f32R = new Float32Array(B), g32L = new Float32Array(B), g32R = new Float32Array(B);
const foldInto = () => { for (let i = 0; i < B; i++) { let l = 0, r = 0; for (let c = 0; c < CH; c++) { const x = lane[c][i]; l += FOLD[c][0] * x; r += FOLD[c][1] * x; } fL[i] = l; fR[i] = r; } };
const stat = { fatGR: 1, sfGmin: 9, sfGmax: 0, mxGR: 1, brG: 1 };

function xbassBlock() {
  foldInto();
  for (let i = 0; i < B; i++) { f32L[i] = fL[i]; f32R[i] = fR[i]; }
  const k0 = xb.k, k1 = xb.regulate(f32L, f32R, B), dk = (k1 - k0) / B; let k = k0;
  for (let i = 0; i < B; i++) {
    xbSum -= xbBuf[xbPos]; const t = (fL[i] + fR[i]) * xb.atten; xbBuf[xbPos] = t; xbSum += t;
    k += dk;
    for (let c = 0; c < CH; c++) { const d = xbDly[c][xbD]; xbDly[c][xbD] = lane[c][i]; lane[c][i] = d; }
    lane[C][i] += SQ2 * k * xbSum;
    xbD = (xbD + 1) % XN; xbPos = (xbPos + 1) % XN;
  }
}
function processBlock() {
  for (const q of pre_f) for (let c = 0; c < CH; c++) { const x = lane[c]; for (let i = 0; i < B; i++) x[i] = biqRun(q, c, x[i]); }
  if (!W) return;
  if (xb && !S.xbassPost) xbassBlock();
  if (pb) for (let p = 0; p < CH / 2; p++) {
    for (let i = 0; i < B; i++) { f32L[i] = lane[2 * p][i]; f32R[i] = lane[2 * p + 1][i]; }
    pb[p].processBlock(f32L, f32R, g32L, g32R, B);
    for (let i = 0; i < B; i++) { lane[2 * p][i] = g32L[i]; lane[2 * p + 1][i] = g32R[i]; }
  }
  if (ft) {
    foldInto();
    for (let i = 0; i < B; i++) {
      const pk = Math.max(Math.abs(fL[i]), Math.abs(fR[i]));
      const cf = pk > ftEnv ? ft.atk : ft.rel;
      ftEnv = pk + cf * (ftEnv - pk);
      const g = ftEnv > ft.thr ? ft.thr / ftEnv : 1.0;
      if (g < stat.fatGR) stat.fatGR = g;
      for (let c = 0; c < CH; c++) {
        const s = SCALE[c];
        const u = fos[c].upsample(K.softKnee(lane[c][i] * g * s, 0.95, 1.1));
        for (let j = 0; j < 4; j++) u[j] = ft._shape(u[j]);
        lane[c][i] = fos[c].downsample(u) / s;
      }
    }
  }
  if (sf) {
    foldInto();
    for (let i = 0; i < B; i++) { f32L[i] = fL[i]; f32R[i] = fR[i]; }
    sf.processBlock(f32L, f32R, g32L, g32R, B, hp);
    for (let i = 0; i < B; i++) {
      sfEi = fL[i] * fL[i] + fR[i] * fR[i] + sfA * (sfEi - fL[i] * fL[i] - fR[i] * fR[i]);
      sfEo = g32L[i] * g32L[i] + g32R[i] * g32R[i] + sfA * (sfEo - g32L[i] * g32L[i] - g32R[i] * g32R[i]);
      if (sfEi > 1e-10) sfG = Math.max(0.05, Math.min(4.0, Math.sqrt(sfEo / sfEi)));
      if (sfG < stat.sfGmin) stat.sfGmin = sfG; if (sfG > stat.sfGmax) stat.sfGmax = sfG;
      for (let c = 0; c < CH; c++) lane[c][i] *= sfG;
    }
  }
  if (rvA) {
    foldInto();
    for (let i = 0; i < B; i++) { f32L[i] = fL[i]; f32R[i] = fR[i]; }
    rvA.processBlock(f32L, f32R, g32L, g32R, B);
    for (let i = 0; i < B; i++) {
      for (let c = 0; c < CH; c++) lane[c][i] *= rvDry;
      lane[SIDE[0]][i] += rvTo * (g32L[i] - rvDry * f32L[i]);
      lane[SIDE[1]][i] += rvTo * (g32R[i] - rvDry * f32R[i]);
    }
    if (rvB) {
      rvB.processBlock(f32L, f32R, g32L, g32R, B);
      for (let i = 0; i < B; i++) {
        lane[REAR[0]][i] += rvTo * (g32L[i] - rvDry * f32L[i]);
        lane[REAR[1]][i] += rvTo * (g32R[i] - rvDry * f32R[i]);
      }
    }
  }
  if (brRef) {                                       // BassRegulator, every lane under T with one shared gain
    const T = brRef.ceil, b0 = brRef.b0, b1 = brRef.b1, b2 = brRef.b2, a1 = brRef.a1, a2 = brRef.a2;
    const lo = new Float64Array(CH);
    for (let i = 0; i < B; i++) {
      let gn = 1.0;
      for (let c = 0; c < CH; c++) {
        const z = 4 * c, x = lane[c][i];
        const y = b0 * x + b1 * brZ[z] + b2 * brZ[z + 1] - a1 * brZ[z + 2] - a2 * brZ[z + 3];
        brZ[z + 1] = brZ[z]; brZ[z] = x; brZ[z + 3] = brZ[z + 2]; brZ[z + 2] = y;
        lo[c] = y;
        const h = x - y, f = y * brG + h;
        if (Math.abs(f) > T && Math.abs(y) > 1e-6) { const q = (T * Math.sign(f) - h) / y; if (q >= 0 && q < gn) gn = q; }
      }
      if (gn < 0.25) gn = 0.25;
      brG = (gn < brG) ? (gn + (brG - gn) * brRef.att) : (gn + (brG - gn) * brRef.rel);
      if (brG < stat.brG) stat.brG = brG;
      for (let c = 0; c < CH; c++) { const x = lane[c][i]; lane[c][i] = lo[c] * brG + (x - lo[c]); }
    }
  }
  if (mx) {                                          // MaximizerPro, one gain for every lane (the page's code, N lanes)
    const boost = mxRef.boost, ceil = mxRef.ceiling, scHP = mxRef.scHP, scMix = mxRef.scMix, att = mxRef.att, rel = mxRef.rel;
    const inv = 1.0 / (SM1 * SM2), hold = mx.hold, sm1 = mx.sm1, sm2 = mx.sm2;
    for (let i = 0; i < B; i++) {
      const bp = mx.bptr;
      let amax = 0;
      for (let c = 0; c < CH; c++) {
        const b = lane[c][i] * boost;
        mx.sc[c] = scHP * (mx.sc[c] + b - mx.scP[c]); mx.scP[c] = b;
        const h = Math.abs(mx.sc[c]), f = Math.abs(b) * scMix, a = h > f ? h : f;
        if (a > amax) amax = a;
        lane[c][i] = b;
      }
      let po = amax / ceil; if (po < 1.0) po = 1.0;
      for (let j = 0; j < 7; j++) { const m = (1 << j) - 1, off = m + (bp & m), pv = hold[off]; hold[off] = po; if (pv > po) po = pv; }
      let g = 1.0 / po;
      let d = mx.det;
      d = g < d ? g + (d - g) * att : g + (d - g) * rel;
      mx.det = d; if (d < g) g = d;
      if (!bp) { mx.a1d = 0; mx.a2d = 0; }
      mx.a1 = mx.a1 - sm1[(bp - SM1) & MM] + g; mx.a1d += g; sm1[bp] = g;
      if (bp === SM1 - 1) mx.a1 = mx.a1d;
      mx.a2 = mx.a2 - sm2[(bp - SM2) & MM] + mx.a1; mx.a2d += mx.a1; sm2[bp] = mx.a1;
      if (bp === SM2 - 1) mx.a2 = mx.a2d;
      let sg = mx.a2 * inv;
      let pk = 0;
      for (let c = 0; c < CH; c++) { const o = mx.d[c][bp]; mx.d[c][bp] = Number.isFinite(lane[c][i]) ? lane[c][i] : 0; lane[c][i] = o; const a = Math.abs(o); if (a > pk) pk = a; }
      if (pk * sg > ceil) sg = ceil / pk;
      if (sg < stat.mxGR) stat.mxGR = sg;
      for (let c = 0; c < CH; c++) lane[c][i] *= sg;
      mx.bptr = (bp + 1) & MM;
    }
  }
  if (xbPostN) xbassBlock();
}

// ---- run: the 12 s in front of the piece (settle), the piece, then D frames more (the latency) -------------------
const START = startS !== undefined ? +startS : 0, COUNT = countS !== undefined ? +countS : P;
if (!(START >= 0 && COUNT > 0 && START + COUNT <= P)) throw new Error('START / COUNT outside the ring');
const WU = Math.min(P, Math.round(12 * SR));
const total = WU + COUNT + D, CHUNK = B * 512;
const inBuf = new Float32Array(CHUNK * CH), outBuf = new Float32Array(CHUNK * CH);
const fdOut = fs.openSync(outF + '.part', 'w');
let measuring = false, outPos = 0, pkIn = 0, pkOut = 0, eIn = 0, eOut = 0, filled = 0;
for (let j0 = 0; j0 < total; j0 += CHUNK) {
  const m = Math.min(CHUNK, total - j0);
  readFrames(START - WU + j0, m, inBuf);
  for (let b0 = 0; b0 < m; b0 += B) {
    const k = Math.min(B, m - b0);
    for (let i = 0; i < B; i++) for (let c = 0; c < CH; c++) lane[c][i] = i < k ? inBuf[(b0 + i) * CH + c] : 0;
    const keepFrom = WU + D;
    if (!measuring && j0 + b0 >= keepFrom) { measuring = true; stat.fatGR = 1; stat.sfGmin = 9; stat.sfGmax = 0; stat.mxGR = 1; stat.brG = 1; }
    processBlock();
    for (let i = 0; i < k; i++) {
      const j = j0 + b0 + i;
      if (j >= WU && j < WU + COUNT) for (let c = 0; c < CH; c++) { const a = inBuf[(b0 + i) * CH + c]; eIn += a * a; if (Math.abs(a) > pkIn) pkIn = Math.abs(a); }
      if (j < keepFrom) continue;
      for (let c = 0; c < CH; c++) { const y = lane[c][i]; outBuf[filled * CH + c] = y; eOut += y * y; if (Math.abs(y) > pkOut) pkOut = Math.abs(y); }
      filled++;
      if (filled === CHUNK) { fs.writeSync(fdOut, Buffer.from(outBuf.buffer, 0, filled * CH * 4)); outPos += filled; filled = 0; }
    }
  }
}
if (filled) { fs.writeSync(fdOut, Buffer.from(outBuf.buffer, 0, filled * CH * 4)); outPos += filled; }
fs.closeSync(fdOut); fs.closeSync(fdIn);
if (outPos !== COUNT) throw new Error('wrote ' + outPos + ' frames, the piece has ' + COUNT);
fs.renameSync(outF + '.part', outF);
const db = (v) => Math.round(200 * Math.log10(v + 1e-30)) / 10;   // 20 log10, 0.1 dB
console.log(JSON.stringify({
  mode: MODE, boost: Math.round(BOOST * 1000) / 1000, pk: Math.round(pkD * 1000) / 1000,
  pkSecs: Math.round(PK_N / SR * 100) / 100, latency: D, frames: P,
  start: START, count: COUNT,
  stages: { lpf: S.gLPF < 16000 ? S.gLPF : 0, mids: S.gMIDS, xbass: !!xb, xbassPost: !!xbPostN, phatbass: !!pb,
            fat: !!ft, soundfield: !!sf, reverb: rvA ? S.revMode + ' ' + S.revWet : false, bassReg: !!brRef, maximizer: !!mx,
            aura: S.aura ? 'skipped (a headphone-only head model)' : false },
  peakInDb: db(pkIn), peakOutDb: db(pkOut), rmsGainDb: db(Math.sqrt(eOut / Math.max(eIn, 1e-30))),
  fatMinGainDb: db(stat.fatGR), sfGainDb: sf ? [db(stat.sfGmin), db(stat.sfGmax)] : null,
  bassRegMinDb: db(stat.brG), maxiMinGainDb: db(stat.mxGR), secs: (Date.now() - t0) / 1000 }));
