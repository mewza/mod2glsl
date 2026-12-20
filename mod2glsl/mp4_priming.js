/* mp4_priming.js - give the audio track of an MP4 written by mp4-muxer 5.2.2 an edit list (edts/elst), so decoders skip the
   AAC encoder's priming and stop at the true end. mp4-muxer writes no edit list; then ffmpeg / Chrome play the FDK encoder's
   2048 priming samples (audio 42.7 ms late) and Apple's decoder cuts its own guess of 2112 (audio 1.3 ms early).
   2026-12-14, mod2glsl page REC. Plain script: node (module.exports) or inline in a page (window.Mp4Priming).

   var out = Mp4Priming.add(u8, priming, keepSamples);   // u8: the finished MP4 bytes; priming: samples to skip
       keepSamples: the true number of input samples (optional; default = everything after the priming)
       -> a new Uint8Array (the input is not changed). Throws on an MP4 it does not understand.                      */
(function (root) {
  "use strict";
  function tag(u8, o) { return String.fromCharCode(u8[o], u8[o + 1], u8[o + 2], u8[o + 3]); }
  function boxes(u8, dv, start, end) {
    var out = [];
    for (var o = start; o + 8 <= end;) {
      var s = dv.getUint32(o), h = 8;
      if (s === 1) { s = Number(dv.getBigUint64(o + 8)); h = 16; } else if (s === 0) s = end - o;
      if (s < h || o + s > end) break;
      out.push({ o: o, size: s, type: tag(u8, o + 4), h: h });
      o += s;
    }
    return out;
  }
  function find(list, t) { for (var i = 0; i < list.length; i++) if (list[i].type === t) return list[i]; return null; }

  function add(input, priming, keepSamples, opts) {
    var roll = !(opts && opts.roll === false);             /* also write the AAC 'roll' sample group (sgpd + sbgp, distance -1) */
    var src = input instanceof Uint8Array ? input : new Uint8Array(input);
    var u8 = new Uint8Array(src);                          /* a copy: offsets are fixed in place below */
    var dv = new DataView(u8.buffer);
    var top = boxes(u8, dv, 0, u8.length), moov = find(top, "moov");
    if (!moov || moov.h !== 8) throw new Error("mp4 edit list: no moov box");
    var kids = boxes(u8, dv, moov.o + 8, moov.o + moov.size), mvhd = find(kids, "mvhd");
    if (!mvhd) throw new Error("mp4 edit list: no mvhd");
    var movieTs = dv.getUint32(mvhd.o + (u8[mvhd.o + 8] === 1 ? 28 : 20));
    var trak = null, tk = null, mediaTs = 0, mediaDur = 0, path = null, nSamples = 0;
    for (var i = 0; i < kids.length && !trak; i++) {
      if (kids[i].type !== "trak") continue;
      var tkKids = boxes(u8, dv, kids[i].o + 8, kids[i].o + kids[i].size), mdia = find(tkKids, "mdia");
      if (!mdia) continue;
      var md = boxes(u8, dv, mdia.o + 8, mdia.o + mdia.size), hdlr = find(md, "hdlr"), mdhd = find(md, "mdhd");
      if (!hdlr || !mdhd || tag(u8, hdlr.o + 16) !== "soun") continue;
      if (find(tkKids, "edts")) throw new Error("mp4 edit list: the audio track has one already");
      var minf = find(md, "minf"), stbl = minf && find(boxes(u8, dv, minf.o + 8, minf.o + minf.size), "stbl");
      if (!stbl) continue;
      var sk = boxes(u8, dv, stbl.o + 8, stbl.o + stbl.size), stsz = find(sk, "stsz");
      if (find(sk, "sgpd") || find(sk, "sbgp")) roll = false;
      nSamples = stsz ? dv.getUint32(stsz.o + 16) : 0;
      path = [kids[i], mdia, minf, stbl];
      var v1 = u8[mdhd.o + 8] === 1;
      mediaTs = dv.getUint32(mdhd.o + (v1 ? 28 : 20));
      mediaDur = v1 ? Number(dv.getBigUint64(mdhd.o + 32)) : dv.getUint32(mdhd.o + 24);
      trak = kids[i]; tk = find(tkKids, "tkhd");
    }
    if (!trak || !tk) throw new Error("mp4 edit list: no audio track");
    priming = Math.max(0, Math.round(priming));
    var keep = keepSamples == null ? mediaDur - priming : Math.min(Math.round(keepSamples), mediaDur - priming);
    if (keep <= 0) throw new Error("mp4 edit list: nothing left after the priming");
    var segDur = Math.round(keep * movieTs / mediaTs);
    var at = tk.o + tk.size, ADD = 36;                      /* edts goes right after tkhd */
    var stblEnd = path[3].o + path[3].size, RADD = roll ? 26 + 28 : 0;   /* sgpd 26 + sbgp 28 at the end of stbl */
    /* every chunk offset that points past an insertion moves (fastStart "in-memory": moov comes before mdat) */
    (function fix(start, end) {
      boxes(u8, dv, start, end).forEach(function (b) {
        if (b.type === "stco" || b.type === "co64") {
          var n = dv.getUint32(b.o + 12), p = b.o + 16;
          for (var k = 0; k < n; k++) {
            if (b.type === "stco") { var v = dv.getUint32(p + 4 * k); dv.setUint32(p + 4 * k, v + (v >= at ? ADD : 0) + (v >= stblEnd ? RADD : 0)); }
            else { var w = dv.getBigUint64(p + 8 * k); dv.setBigUint64(p + 8 * k, w + BigInt((w >= BigInt(at) ? ADD : 0) + (w >= BigInt(stblEnd) ? RADD : 0))); }
          }
        } else if (b.type === "trak" || b.type === "mdia" || b.type === "minf" || b.type === "stbl") fix(b.o + 8, b.o + b.size);
      });
    })(moov.o + 8, moov.o + moov.size);
    /* the audio track's presentation length = the edited one */
    if (u8[tk.o + 8] === 1) dv.setBigUint64(tk.o + 36, BigInt(segDur)); else dv.setUint32(tk.o + 28, segDur >>> 0);
    dv.setUint32(trak.o, trak.size + ADD + RADD);
    for (var q = 1; q < 4; q++) dv.setUint32(path[q].o, path[q].size + RADD);   /* mdia, minf, stbl */
    dv.setUint32(moov.o, moov.size + ADD + RADD);
    var e = new Uint8Array(ADD), ev = new DataView(e.buffer);
    ev.setUint32(0, ADD); e.set([0x65, 0x64, 0x74, 0x73], 4);                    /* edts */
    ev.setUint32(8, ADD - 8); e.set([0x65, 0x6c, 0x73, 0x74], 12);               /* elst, version 0, flags 0 */
    ev.setUint32(16, 0); ev.setUint32(20, 1);                                    /* one entry */
    ev.setUint32(24, segDur >>> 0); ev.setInt32(28, priming); ev.setInt16(32, 1); ev.setInt16(34, 0);
    var r = new Uint8Array(RADD), rv = new DataView(r.buffer);
    if (roll) {
      rv.setUint32(0, 26); r.set([0x73, 0x67, 0x70, 0x64], 4); rv.setUint32(8, 0x01000000);   /* sgpd, version 1 */
      r.set([0x72, 0x6f, 0x6c, 0x6c], 12); rv.setUint32(16, 2); rv.setUint32(20, 1); rv.setInt16(24, -1);   /* 'roll', length 2, 1 entry: -1 */
      rv.setUint32(26, 28); r.set([0x73, 0x62, 0x67, 0x70], 30); rv.setUint32(34, 0);           /* sbgp, version 0 */
      r.set([0x72, 0x6f, 0x6c, 0x6c], 38); rv.setUint32(42, 1); rv.setUint32(46, nSamples); rv.setUint32(50, 1);   /* all samples -> entry 1 */
    }
    var out = new Uint8Array(u8.length + ADD + RADD);
    out.set(u8.subarray(0, at), 0); out.set(e, at);
    out.set(u8.subarray(at, stblEnd), at + ADD); out.set(r, stblEnd + ADD); out.set(u8.subarray(stblEnd), stblEnd + ADD + RADD);
    return out;
  }
  var Mp4Priming = { add: add };
  if (typeof module !== "undefined" && module.exports) module.exports = Mp4Priming;
  else root.Mp4Priming = Mp4Priming;
})(typeof self !== "undefined" ? self : this);
