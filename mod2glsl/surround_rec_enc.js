/* surround_rec_enc.js - node side of surround_rec.py: interleaved float32 PCM on stdin -> raw AAC access units (FDK AAC,
   fdkaacenc.wasm = the encoder the mod2glsl page itself uses for its stereo REC). 2026-12-14, for the page REC menu's
   "AAC 7.1" / "AAC 5.1" (user: "7.1 adts mp4 vid", "it should be a popup menu at the bottom").

   node surround_rec_enc.js CHANNELS RATE BITRATE BANDWIDTH OUT_PREFIX
     stdin : interleaved little-endian float32 frames, WAV channel order (7.1 = L R C LFE Lrear Rrear Ls Rs)
     writes: OUT_PREFIX.aus  (the access units, back to back)
             OUT_PREFIX.json ({asc (base64), delay, delayCore, frameLength, bandwidth, bitrate, channelMode, version,
                               frames (input frames read), sizes (one per access unit), clipped})
   Nothing here plays audio. */
"use strict";
var fs = require("fs"), path = require("path");
var FdkAac = require(path.join(__dirname, "fdkaac_enc.js"));

var argv = process.argv.slice(2);
if (argv.length < 5) { console.error("usage: node surround_rec_enc.js CHANNELS RATE BITRATE BANDWIDTH OUT_PREFIX"); process.exit(2); }
var CH = argv[0] | 0, SR = argv[1] | 0, BR = argv[2] | 0, BW = argv[3] | 0, OUT = argv[4];
var enc = FdkAac.create(fs.readFileSync(path.join(__dirname, "fdkaacenc.wasm")));
var info = enc.open({ channels: CH, sampleRate: SR, bitrate: BR, bandwidth: BW, transport: 0 });

var BLOCK = 16384;                                   /* frames per encode call */
var fd = fs.openSync(OUT + ".aus", "w"), sizes = [], frames = 0;
var pend = Buffer.alloc(0), planar = [];
for (var c = 0; c < CH; c++) planar.push(new Float32Array(BLOCK));

function put(aus) {
  for (var i = 0; i < aus.length; i++) { fs.writeSync(fd, aus[i]); sizes.push(aus[i].length); }
}
function encodeFrames(buf, n) {                      /* buf: n interleaved frames */
  var f32 = new Float32Array(buf.buffer, buf.byteOffset, n * CH);
  for (var c = 0; c < CH; c++) { var p = planar[c]; for (var i = 0; i < n; i++) p[i] = f32[i * CH + c]; }
  put(enc.encode(n === BLOCK ? planar : planar.map(function (a) { return a.subarray(0, n); }), n));
  frames += n;
}
var FB = BLOCK * CH * 4;
process.stdin.on("data", function (chunk) {
  pend = pend.length ? Buffer.concat([pend, chunk]) : chunk;
  var off = 0;
  while (pend.length - off >= FB) {
    var b = Buffer.from(pend.subarray(off, off + FB));    /* a 4-byte aligned copy */
    encodeFrames(b, BLOCK); off += FB;
  }
  pend = pend.subarray(off);
});
process.stdin.on("end", function () {
  var rest = Math.floor(pend.length / (CH * 4));
  if (rest) encodeFrames(Buffer.from(pend.subarray(0, rest * CH * 4)), rest);
  put(enc.flush());
  var clipped = enc.clipped();
  enc.close();
  fs.closeSync(fd);
  fs.writeFileSync(OUT + ".json", JSON.stringify({
    asc: Buffer.from(info.asc).toString("base64"), delay: info.delay, delayCore: info.delayCore,
    frameLength: info.frameLength, bandwidth: info.bandwidth, bitrate: info.bitrate, channelMode: info.channelMode,
    version: info.version, frames: frames, sizes: sizes, clipped: clipped }));
});
