/* fdkaacenc.wasm (loaded by this file) is the Fraunhofer FDK AAC encoder from UNMODIFIED fdk-aac 2.0.3
   (FDK Tools 3.1.0, AAC Encoder 4.0.1; source: https://github.com/mstorsjo/fdk-aac, tag v2.0.3), compiled to WebAssembly
   with a small bridge (fdkenc_glue.cpp, no FDK code changed). The FDK licence text, as its NOTICE file gives it:

Software License for The Fraunhofer FDK AAC Codec Library for Android

© Copyright  1995 - 2018 Fraunhofer-Gesellschaft zur Förderung der angewandten
Forschung e.V. All rights reserved.

 1.    INTRODUCTION
The Fraunhofer FDK AAC Codec Library for Android ("FDK AAC Codec") is software
that implements the MPEG Advanced Audio Coding ("AAC") encoding and decoding
scheme for digital audio. This FDK AAC Codec software is intended to be used on
a wide variety of Android devices.

AAC's HE-AAC and HE-AAC v2 versions are regarded as today's most efficient
general perceptual audio codecs. AAC-ELD is considered the best-performing
full-bandwidth communications codec by independent studies and is widely
deployed. AAC has been standardized by ISO and IEC as part of the MPEG
specifications.

Patent licenses for necessary patent claims for the FDK AAC Codec (including
those of Fraunhofer) may be obtained through Via Licensing
(www.vialicensing.com) or through the respective patent owners individually for
the purpose of encoding or decoding bit streams in products that are compliant
with the ISO/IEC MPEG audio standards. Please note that most manufacturers of
Android devices already license these patent claims through Via Licensing or
directly from the patent owners, and therefore FDK AAC Codec software may
already be covered under those patent licenses when it is used for those
licensed purposes only.

Commercially-licensed AAC software libraries, including floating-point versions
with enhanced sound quality, are also available from Fraunhofer. Users are
encouraged to check the Fraunhofer website for additional applications
information and documentation.

2.    COPYRIGHT LICENSE

Redistribution and use in source and binary forms, with or without modification,
are permitted without payment of copyright license fees provided that you
satisfy the following conditions:

You must retain the complete text of this software license in redistributions of
the FDK AAC Codec or your modifications thereto in source code form.

You must retain the complete text of this software license in the documentation
and/or other materials provided with redistributions of the FDK AAC Codec or
your modifications thereto in binary form. You must make available free of
charge copies of the complete source code of the FDK AAC Codec and your
modifications thereto to recipients of copies in binary form.

The name of Fraunhofer may not be used to endorse or promote products derived
from this library without prior written permission.

You may not charge copyright license fees for anyone to use, copy or distribute
the FDK AAC Codec software or your modifications thereto.

Your modified versions of the FDK AAC Codec must carry prominent notices stating
that you changed the software and the date of any change. For modified versions
of the FDK AAC Codec, the term "Fraunhofer FDK AAC Codec Library for Android"
must be replaced by the term "Third-Party Modified Version of the Fraunhofer FDK
AAC Codec Library for Android."

3.    NO PATENT LICENSE

NO EXPRESS OR IMPLIED LICENSES TO ANY PATENT CLAIMS, including without
limitation the patents of Fraunhofer, ARE GRANTED BY THIS SOFTWARE LICENSE.
Fraunhofer provides no warranty of patent non-infringement with respect to this
software.

You may use this FDK AAC Codec software or modifications thereto only for
purposes that are authorized by appropriate patent licenses.

4.    DISCLAIMER

This FDK AAC Codec software is provided by Fraunhofer on behalf of the copyright
holders and contributors "AS IS" and WITHOUT ANY EXPRESS OR IMPLIED WARRANTIES,
including but not limited to the implied warranties of merchantability and
fitness for a particular purpose. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR
CONTRIBUTORS BE LIABLE for any direct, indirect, incidental, special, exemplary,
or consequential damages, including but not limited to procurement of substitute
goods or services; loss of use, data, or profits, or business interruption,
however caused and on any theory of liability, whether in contract, strict
liability, or tort (including negligence), arising in any way out of the use of
this software, even if advised of the possibility of such damage.

5.    CONTACT INFORMATION

Fraunhofer Institute for Integrated Circuits IIS
Attention: Audio and Multimedia Departments - FDK AAC LL
Am Wolfsmantel 33
91058 Erlangen, Germany

www.iis.fraunhofer.de/amm
amm-info@iis.fraunhofer.de
*/
/* fdkaac_enc.js - JS side of fdkaacenc.wasm (the Fraunhofer FDK AAC encoder, upstream fdk-aac 2.0.3, built by
   /Users/demos/Documents/MOD2GLSL/mod2glsl_dist_work/fdk_wasm/build_fdkenc_wasm.sh). 2026-12-14, for the mod2glsl page's REC.
   Plain script: works in node (require / module.exports), in a Worker (self.FdkAac) and inline in a page.

   var enc = FdkAac.create(wasmBytes);            // sync: compiles + instantiates (small module, fine in a worker)
   var info = enc.open({channels:2, sampleRate:48000, bitrate:320000});   // transport 0 = raw AUs (MP4), 2 = ADTS (.aac)
       -> {asc:Uint8Array, delay, frameLength, bandwidth, bitrate, version}
   var aus = enc.encode([Float32Array L, Float32Array R], n);   // planar float, WAV channel order; -> [Uint8Array AU, ...]
   aus = enc.flush();                              // the tail; then enc.close()
   Channel order (WAV): 5.1 = L R C LFE Ls Rs; 7.1 (FDK MODE_7_1_REAR_SURROUND, PCE) = L R C LFE Lrear Rrear Ls Rs. */
(function (root) {
  "use strict";
  var P = { AOT: 0x0100, BITRATE: 0x0101, BITRATEMODE: 0x0102, SAMPLERATE: 0x0103, CHANNELMODE: 0x0106,
            CHANNELORDER: 0x0107, AFTERBURNER: 0x0200, BANDWIDTH: 0x0203, TRANSMUX: 0x0300 };

  function importsFor(module, getMem) {
    function dv() { return new DataView(getMem().buffer); }
    var wasi = {
      fd_write: function (fd, iov, iovcnt, pnum) {          /* the FDK prints only on errors; count the bytes, drop them */
        if (!getMem()) return 0; var d = dv(), t = 0;
        for (var i = 0; i < iovcnt; i++) t += d.getUint32(iov + i * 8 + 4, true);
        d.setUint32(pnum, t, true); return 0;
      },
      proc_exit: function (code) { throw new Error("fdkaacenc.wasm exited (" + code + ")"); },
      clock_time_get: function (clk, prec, ptr) { if (getMem()) dv().setBigUint64(ptr >>> 0, BigInt(Date.now()) * 1000000n, true); return 0; },
      environ_sizes_get: function (a, b) { if (getMem()) { var d = dv(); d.setUint32(a, 0, true); d.setUint32(b, 0, true); } return 0; },
      args_sizes_get: function (a, b) { if (getMem()) { var d = dv(); d.setUint32(a, 0, true); d.setUint32(b, 0, true); } return 0; }
    };
    var imp = {};
    WebAssembly.Module.imports(module).forEach(function (m) {
      if (m.kind !== "function") return;
      var ns = imp[m.module] || (imp[m.module] = {});
      ns[m.name] = (m.module === "wasi_snapshot_preview1" && wasi[m.name]) || function () { return 0; };
    });
    return imp;
  }

  function Encoder(instance) {
    this.X = instance.exports;
    if (this.X._initialize) this.X._initialize();
    this.ch = 0;
  }
  Encoder.prototype.mem = function () { return this.X.memory.buffer; };
  Encoder.prototype.cstr = function (ptr) {
    var u8 = new Uint8Array(this.mem()), s = "";
    for (var i = ptr; u8[i]; i++) s += String.fromCharCode(u8[i]);
    return s;
  };
  Encoder.prototype.open = function (o) {
    var X = this.X;
    var r = X.fdk_open(o.channels | 0, o.sampleRate | 0, o.bitrate | 0, o.aot == null ? 2 : o.aot, o.transport | 0,
                       o.afterburner == null ? 1 : o.afterburner, o.bandwidth | 0, o.chmode | 0, o.dither == null ? 1 : o.dither);
    if (r !== 0) throw new Error("FDK AAC open failed (" + r + ", AACENC error 0x" + (X.fdk_last_error() >>> 0).toString(16) + ")");
    this.ch = o.channels | 0;
    this.rate = o.sampleRate | 0;
    this.cap = X.fdk_in_cap();
    this.asc = new Uint8Array(this.mem(), X.fdk_asc(), X.fdk_asc_size()).slice();
    this.delay = X.fdk_delay();
    this.frameLength = X.fdk_frame_length();
    return { asc: this.asc, delay: this.delay, delayCore: X.fdk_delay_core(), frameLength: this.frameLength,
             bandwidth: X.fdk_get_param(P.BANDWIDTH), bitrate: X.fdk_get_param(P.BITRATE),
             channelMode: X.fdk_get_param(P.CHANNELMODE), version: this.cstr(X.fdk_version()) };
  };
  Encoder.prototype.take = function (count) {
    var X = this.X, out = [];
    if (count < 0) throw new Error("FDK AAC encode failed (" + count + ", AACENC error 0x" + (X.fdk_last_error() >>> 0).toString(16) + ")");
    if (!count) return out;
    var sizes = new Int32Array(this.mem(), X.fdk_au_sizes(), count), off = X.fdk_out_buf();
    for (var i = 0; i < count; i++) { out.push(new Uint8Array(this.mem(), off, sizes[i]).slice()); off += sizes[i]; }
    return out;
  };
  /* planar: array of per-channel Float32Arrays (or one packed planar Float32Array: channel c at c*n) */
  Encoder.prototype.encode = function (planar, n) {
    var X = this.X, aus = [], packed = !Array.isArray(planar);
    for (var o = 0; o < n;) {
      var k = Math.min(this.cap, n - o), base = X.fdk_in_buf() >> 2, f32 = new Float32Array(this.mem());
      for (var c = 0; c < this.ch; c++) {
        var src = packed ? planar.subarray(c * n + o, c * n + o + k) : planar[Math.min(c, planar.length - 1)].subarray(o, o + k);
        f32.set(src, base + c * k);
      }
      var got = this.take(X.fdk_encode(k));
      for (var j = 0; j < got.length; j++) aus.push(got[j]);
      o += k;
    }
    return aus;
  };
  Encoder.prototype.flush = function () {
    var aus = [];
    for (var guard = 0; guard < 256; guard++) {
      var got = this.take(this.X.fdk_flush());
      if (!got.length) break;
      for (var j = 0; j < got.length; j++) aus.push(got[j]);
    }
    return aus;
  };
  Encoder.prototype.clipped = function () { return this.X.fdk_clipped(); };
  Encoder.prototype.close = function () { this.X.fdk_close(); };

  var FdkAac = {
    PARAM: P,
    create: function (bytes) {
      var module = bytes instanceof WebAssembly.Module ? bytes : new WebAssembly.Module(bytes);
      var inst = null;
      inst = new WebAssembly.Instance(module, importsFor(module, function () { return inst && inst.exports.memory; }));
      return new Encoder(inst);
    }
  };
  if (typeof module !== "undefined" && module.exports) module.exports = FdkAac;
  else root.FdkAac = FdkAac;
})(typeof self !== "undefined" ? self : this);
