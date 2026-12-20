/* surround_rec_cut.js - the page REC's "AAC 7.1" / "AAC 5.1" takes: which access units of the build's looped track
   (PAGE_rec71.js / PAGE_rec51.js, made by surround_rec.py) make the song span the page played during a take.
   2026-12-14 (user: "7.1 adts mp4 vid", "it should be a popup menu at the bottom"). Plain script: inline in the page
   (window.RecSurround) or node (module.exports).

   RecSurround.prepare(track)            // base64 -> bytes, once (the track object of window.__M2G_RECSURR["71"])
   var p = RecSurround.plan(track, songSec, secs);
       songSec: the song position (s, 0 .. one loop) the take starts at, read off the page's audio clock
       secs   : how much song time the take lasted (s)
       -> {idx: [ring frame index per access unit], mediaTime: samples the edit list skips (the AAC delay + the
           start inside the first frame + one frame of decoder priming), keep: samples played, scale: the movie
           runs this much slower than real time (the ring's length / the song's: <= 1.0002)}
   RecSurround.au(track, i)              // access unit i of the ring (a Uint8Array view)
   RecSurround.interleave(mp4)           // the finished take with its chunks in time order (a new Uint8Array)
   RecSurround.merge(main, extra)        // main (video + stereo) with extra's one audio track added last (2026-12-16)

   The ring: frames 0 .. N-1 hold one loop of the song, resampled to N * 1024 samples, encoded with the song's end in
   front and its start behind, so frame N-1 runs into frame 0 like any two neighbours. Decoder output sample p of the
   ring = ring sample p - delay (mod the loop). The frame before the first one wanted goes in as priming (AAC overlaps
   each frame with the one before; the edit list skips that frame's output). */
(function (root) {
  "use strict";
  function b64(s) {
    if (typeof Buffer !== "undefined") return new Uint8Array(Buffer.from(s, "base64"));
    if (typeof Uint8Array.fromBase64 === "function") return Uint8Array.fromBase64(s);
    var bin = atob(s), u = new Uint8Array(bin.length);
    for (var i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i);
    return u;
  }
  function prepare(t) {
    if (t._aus) return t;
    var a = b64(t.aus), sz = b64(t.sizes), N = t.frames | 0;
    if (sz.length !== 2 * N) throw new Error("REC track: " + (sz.length >> 1) + " frame sizes for " + N + " frames");
    var offs = new Uint32Array(N + 1);
    for (var i = 0; i < N; i++) offs[i + 1] = offs[i] + (sz[2 * i] | (sz[2 * i + 1] << 8));
    if (offs[N] !== a.length) throw new Error("REC track: frame sizes add up to " + offs[N] + " bytes, the track has " + a.length);
    t._aus = a; t._offs = offs; t._asc = b64(t.asc);
    t.aus = null; t.sizes = null;                      /* the base64 text is not needed any more */
    return t;
  }
  function plan(t, songSec, secs) {
    var n = t.songSamples, P = t.period, N = t.frames, F = P / N, sr = t.sr;
    var scale = P / n;
    var u0 = Math.round(songSec * sr * scale);         /* ring sample at the take's start */
    var p0 = ((u0 + t.delay) % P + P) % P;             /* decoder output position of that sample */
    var c0 = Math.floor(p0 / F);
    var mediaTime = F + (p0 - c0 * F);                 /* one priming frame + the start inside frame c0 */
    var keep = Math.max(1, Math.round(secs * sr * scale));
    var K = Math.ceil((mediaTime + keep) / F), idx = new Array(K);
    for (var k = 0; k < K; k++) idx[k] = ((c0 - 1 + k) % N + N) % N;
    return { idx: idx, mediaTime: mediaTime, keep: keep, scale: scale, u0: u0, frameLength: F };
  }
  function au(t, i) { return t._aus.subarray(t._offs[i], t._offs[i + 1]); }
  /* interleave(mp4) -> a new Uint8Array: the same MP4 with its mdat's chunks in time order (audio first on a tie) and
     the stco / co64 offsets moved. Every sample's bytes, the sample tables, the edit list and the roll group stay as
     they are. 2026-12-15: a take adds its whole surround track at the stop, so mp4-muxer wrote every audio chunk
     behind all of the video (the user's laser fear take: the first audio byte at 44 MB of 51 MB). QuickTime and
     ffmpeg read by time and played it; Surrealizer's MP4 reader takes whichever track's next sample sits earlier in
     the file, filled its video buffer with the first ~5 MB of video, never reached the sound and stalled (black
     screen, no sound). Wants one moov before one mdat (mp4-muxer's fastStart "in-memory"). */
  function interleave(input) {
    var src = input instanceof Uint8Array ? input : new Uint8Array(input);
    var dv = new DataView(src.buffer, src.byteOffset, src.byteLength);
    function tag(o) { return String.fromCharCode(src[o], src[o + 1], src[o + 2], src[o + 3]); }
    function u32(o) { return dv.getUint32(o); }
    function u64(o) { return dv.getUint32(o) * 4294967296 + dv.getUint32(o + 4); }
    function boxes(off, end) {
      var out = [];
      while (off + 8 <= end) {
        var sz = u32(off), t = tag(off + 4), h = 8;
        if (sz === 1) { sz = u64(off + 8); h = 16; } else if (sz === 0) sz = end - off;
        if (sz < h || off + sz > end) throw new Error("bad box " + t + " at " + off);
        out.push({ t: t, o: off, h: h, s: sz });
        off += sz;
      }
      return out;
    }
    var CONT = { moov: 1, trak: 1, mdia: 1, minf: 1, stbl: 1, edts: 1, dinf: 1 };
    function find(off, end, path) {
      var res = [], bs = boxes(off, end);
      for (var i = 0; i < bs.length; i++) {
        var b = bs[i];
        if (b.t !== path[0]) continue;
        if (path.length === 1) res.push(b);
        else if (CONT[b.t]) res = res.concat(find(b.o + b.h, b.o + b.s, path.slice(1)));
      }
      return res;
    }
    var top = boxes(0, src.length), moov = null, mdat = null, im = -1, id = -1;
    for (var i = 0; i < top.length; i++) {
      if (top[i].t === "moov") { if (moov) throw new Error("two moov boxes"); moov = top[i]; im = i; }
      if (top[i].t === "mdat") { if (mdat) throw new Error("two mdat boxes"); mdat = top[i]; id = i; }
    }
    if (!moov || !mdat || im > id) throw new Error("wants one moov before one mdat");
    var mdData = mdat.o + mdat.h, mdEnd = mdat.o + mdat.s, chunks = [], traks = find(moov.o + moov.h, moov.o + moov.s, ["trak"]);
    for (var ti = 0; ti < traks.length; ti++) {
      var a = traks[ti].o + traks[ti].h, e = traks[ti].o + traks[ti].s;
      var one = function (path) { var r = find(a, e, path); if (!r.length) throw new Error("no " + path.join("/")); return r[0]; };
      var md = one(["mdia", "mdhd"]), v = src[md.o + md.h], ts = u32(md.o + md.h + 4 + (v ? 16 : 8));
      var hd = one(["mdia", "hdlr"]), kind = tag(hd.o + hd.h + 8);
      var b = one(["mdia", "minf", "stbl", "stts"]), q = b.o + b.h + 4, n = u32(q), times = [], t = 0, j, k;
      for (k = 0; k < n; k++) { var cnt = u32(q + 4 + 8 * k), dur = u32(q + 8 + 8 * k); for (j = 0; j < cnt; j++) { times.push(t); t += dur; } }
      b = one(["mdia", "minf", "stbl", "stsz"]); q = b.o + b.h + 4;
      var fixed = u32(q), ns = u32(q + 4), sizes = new Array(ns);
      for (k = 0; k < ns; k++) sizes[k] = fixed || u32(q + 8 + 4 * k);
      var co = find(a, e, ["mdia", "minf", "stbl", "stco"]), wide = !co.length;
      co = wide ? one(["mdia", "minf", "stbl", "co64"]) : co[0];
      var qc = co.o + co.h + 4, nc = u32(qc), w = wide ? 8 : 4;
      b = one(["mdia", "minf", "stbl", "stsc"]); q = b.o + b.h + 4;
      var nr = u32(q), per = [];
      for (k = 0; k < nr; k++) {
        var first = u32(q + 4 + 12 * k), spc = u32(q + 8 + 12 * k), last = k + 1 < nr ? u32(q + 4 + 12 * (k + 1)) - 1 : nc;
        for (j = first; j <= last; j++) per.push(spc);
      }
      var tot = 0; for (k = 0; k < per.length; k++) tot += per[k];
      if (per.length !== nc || tot !== ns || times.length !== ns) throw new Error("track " + ti + ": the sample tables disagree");
      var s0 = 0;
      for (var c = 0; c < nc; c++) {
        var at = qc + 4 + w * c, size = 0;
        for (j = 0; j < per[c]; j++) size += sizes[s0 + j];
        chunks.push({ time: times[s0] / ts, off: wide ? u64(at) : u32(at), size: size, at: at, wide: wide,
                      aud: kind === "soun" ? 0 : 1, tr: ti, c: c });
        s0 += per[c];
      }
    }
    var byOff = chunks.slice().sort(function (x, y) { return x.off - y.off; });
    for (i = 0; i < byOff.length; i++) {
      var ch = byOff[i];
      if (ch.off < mdData || ch.off + ch.size > mdEnd) throw new Error("a chunk outside the mdat");
      if (i && byOff[i - 1].off + byOff[i - 1].size > ch.off) throw new Error("chunks overlap");
    }
    var order = chunks.slice().sort(function (x, y) { return x.time - y.time || x.aud - y.aud || x.tr - y.tr || x.c - y.c; });
    var out = new Uint8Array(src.length), odv = new DataView(out.buffer), pos = mdData;
    out.set(src.subarray(0, mdData));
    for (i = 0; i < order.length; i++) {
      var o = order[i];
      out.set(src.subarray(o.off, o.off + o.size), pos);
      if (o.wide) { odv.setUint32(o.at, Math.floor(pos / 4294967296)); odv.setUint32(o.at + 4, pos >>> 0); }
      else { if (pos > 4294967295) throw new Error("a 32-bit stco cannot hold the new offset"); odv.setUint32(o.at, pos); }
      pos += o.size;
    }
    out.set(src.subarray(mdEnd), mdEnd);          /* anything after the mdat as it was; unused mdat bytes are zeros */
    return out;
  }
  /* merge(main, extra) -> a new Uint8Array: main (mp4-muxer's video + stereo AAC) with extra's one audio track (mp4-muxer,
     audio only: the 7.1 / 5.1 track) added as the last track, its bytes after main's in the one mdat. Both files want one
     moov before one mdat; their edit lists stay as they are. 2026-12-16 (user: "Yes, add it" - a stereo first track in the
     7.1 / 5.1 takes): browsers play the FIRST audio track and fold a 7.1 one to stereo on their own (Firefox scales every
     channel down: front x0.389 = -8.2 dB), so takes played quietly there. Now the page's own stereo mix goes first; both
     audio tracks share alternate group 1, the stereo one enabled and the surround one not (QuickTime / Safari play the
     stereo and list the other); Surrealizer's MP4 readers take the audio track with the most channels. */
  function merge(mainIn, extraIn) {
    function P(u) {
      var dv = new DataView(u.buffer, u.byteOffset, u.byteLength);
      var p = {
        u: u, dv: dv,
        tag: function (o) { return String.fromCharCode(u[o], u[o + 1], u[o + 2], u[o + 3]); },
        u32: function (o) { return dv.getUint32(o); },
        u64: function (o) { return dv.getUint32(o) * 4294967296 + dv.getUint32(o + 4); },
        boxes: function (off, end) {
          var out = [];
          while (off + 8 <= end) {
            var sz = p.u32(off), t = p.tag(off + 4), h = 8;
            if (sz === 1) { sz = p.u64(off + 8); h = 16; } else if (sz === 0) sz = end - off;
            if (sz < h || off + sz > end) throw new Error("merge: bad box " + t + " at " + off);
            out.push({ t: t, o: off, h: h, s: sz });
            off += sz;
          }
          return out;
        },
        kids: function (b, t) { return p.boxes(b.o + b.h, b.o + b.s).filter(function (k) { return k.t === t; }); },
        one: function (b, path) {
          var cur = [b];
          for (var i = 0; i < path.length; i++) {
            var nx = [];
            for (var j = 0; j < cur.length; j++) nx = nx.concat(p.kids(cur[j], path[i]));
            cur = nx;
          }
          if (cur.length !== 1) throw new Error("merge: " + cur.length + " x " + path.join("/"));
          return cur[0];
        }
      };
      var top = p.boxes(0, u.length), im = -1, id = -1;
      for (var i = 0; i < top.length; i++) {
        if (top[i].t === "moov") { if (im >= 0) throw new Error("merge: two moov boxes"); im = i; }
        if (top[i].t === "mdat") { if (id >= 0) throw new Error("merge: two mdat boxes"); id = i; }
      }
      if (im < 0 || id < 0 || im > id) throw new Error("merge: wants one moov before one mdat");
      p.moov = top[im]; p.mdat = top[id];
      p.traks = p.kids(p.moov, "trak");
      p.mvhd = p.one(p.moov, ["mvhd"]);
      var mv = p.mvhd.o + p.mvhd.h;
      p.mvV1 = u[mv] === 1;
      p.movieTs = p.u32(mv + (p.mvV1 ? 20 : 12));
      p.kind = function (tr) { var hd = p.one(tr, ["mdia", "hdlr"]); return p.tag(hd.o + hd.h + 8); };
      return p;
    }
    function tkhdAt(p, tr) {   /* field offsets in tkhd, version 0 or 1 */
      var b = p.one(tr, ["tkhd"]), o = b.o + b.h, v1 = p.u[o] === 1;
      return { o: o, v1: v1, id: o + (v1 ? 20 : 12), dur: o + (v1 ? 28 : 20), alt: o + (v1 ? 46 : 34) };
    }
    function getDur(dv, at, v1) { return v1 ? dv.getUint32(at) * 4294967296 + dv.getUint32(at + 4) : dv.getUint32(at); }
    function setDur(dv, at, v1, x) {
      if (v1) { dv.setUint32(at, Math.floor(x / 4294967296)); dv.setUint32(at + 4, x >>> 0); }
      else { if (x > 4294967295) throw new Error("merge: duration does not fit"); dv.setUint32(at, x >>> 0); }
    }
    function moveOffsets(p, tr, dv, base, map) {   /* every stco / co64 entry of trak tr: x -> map(x), written into dv at (its place - base) */
      var st = p.one(tr, ["mdia", "minf", "stbl"]), cs = p.kids(st, "stco"), wide = !cs.length;
      if (wide) cs = p.kids(st, "co64");
      if (cs.length !== 1) throw new Error("merge: no single stco / co64");
      var q = cs[0].o + cs[0].h + 4, n = p.u32(q), w = wide ? 8 : 4;
      for (var k = 0; k < n; k++) {
        var at = q + 4 + w * k, x = map(wide ? p.u64(at) : p.u32(at));
        if (wide) { dv.setUint32(at - base, Math.floor(x / 4294967296)); dv.setUint32(at - base + 4, x >>> 0); }
        else { if (x > 4294967295) throw new Error("merge: a 32-bit stco cannot hold the new offset"); dv.setUint32(at - base, x >>> 0); }
      }
    }
    var A = P(mainIn instanceof Uint8Array ? mainIn : new Uint8Array(mainIn));
    var B = P(extraIn instanceof Uint8Array ? extraIn : new Uint8Array(extraIn));
    var aAud = A.traks.filter(function (t) { return A.kind(t) === "soun"; });
    var bAud = B.traks.filter(function (t) { return B.kind(t) === "soun"; });
    if (aAud.length !== 1 || bAud.length !== 1) throw new Error("merge: wants one audio track in each file (" + aAud.length + ", " + bAud.length + ")");
    var bt = bAud[0], Tb = bt.s;
    if (bt.h !== 8) throw new Error("merge: a 64-bit trak header");
    /* the new layout: [A before moov][A's moov + B's trak][A between moov and mdat][mdat header][A's data][B's data][A after mdat] */
    var aData = A.mdat.o + A.mdat.h, aEnd = A.mdat.o + A.mdat.s, bData = B.mdat.o + B.mdat.h, bEnd = B.mdat.o + B.mdat.s;
    var dataLen = (aEnd - aData) + (bEnd - bData), hdr = A.mdat.h;
    if (hdr === 8 && dataLen + 8 > 4294967295) hdr = 16;
    var moovEnd = A.moov.o + A.moov.s, newMdat = A.mdat.o + Tb, newData = newMdat + hdr;
    var out = new Uint8Array(A.u.length + Tb + (hdr - A.mdat.h) + (bEnd - bData)), odv = new DataView(out.buffer);
    out.set(A.u.subarray(0, moovEnd), 0);
    /* B's trak, made track N+1 of A: id, alternate group 1, in the movie but not enabled, durations in A's movie units */
    var T = new Uint8Array(Tb), tdv = new DataView(T.buffer);
    T.set(B.u.subarray(bt.o, bt.o + Tb));
    var mv = A.mvhd.o + A.mvhd.h, nextAt = mv + (A.mvV1 ? 108 : 96), maxId = 0;
    A.traks.forEach(function (t) { var k = tkhdAt(A, t); maxId = Math.max(maxId, A.u32(k.id)); });
    var newId = Math.max(A.u32(nextAt), maxId + 1);
    var bk = tkhdAt(B, bt), r = A.movieTs / B.movieTs;
    tdv.setUint32(bk.id - bt.o, newId);
    tdv.setUint32(bk.o - bt.o, ((B.u[bk.o] & 0xff) << 24) | 0x000002);           /* version kept; flags: in movie, not enabled */
    tdv.setUint16(bk.alt - bt.o, 1);
    var bDur = Math.round(getDur(B.dv, bk.dur, bk.v1) * r);
    setDur(tdv, bk.dur - bt.o, bk.v1, bDur);
    if (r !== 1) {   /* edit list segment durations are in movie units as well */
      B.kids(bt, "edts").forEach(function (ed) {
        B.kids(ed, "elst").forEach(function (el) {
          var o = el.o + el.h, v1 = B.u[o] === 1, n = B.u32(o + 4), w = v1 ? 20 : 12;
          for (var k = 0; k < n; k++) { var at = o + 8 + w * k; setDur(tdv, at - bt.o, v1, Math.round(getDur(B.dv, at, v1) * r)); }
        });
      });
    }
    moveOffsets(B, bt, tdv, bt.o, function (x) {
      if (x < bData || x > bEnd) throw new Error("merge: a chunk outside the extra mdat");
      return x - bData + newData + (aEnd - aData);
    });
    out.set(T, moovEnd);
    out.set(A.u.subarray(moovEnd, A.mdat.o), moovEnd + Tb);
    /* A's own tables, now in out (same place up to moovEnd): chunks move by the trak and a grown mdat header; the stereo
       track joins group 1 and stays enabled; mvhd: the next free track id, the longer duration; moov grows by the trak */
    A.traks.forEach(function (t) {
      moveOffsets(A, t, odv, 0, function (x) {
        if (x < aData || x > aEnd) throw new Error("merge: a chunk outside the main mdat");
        return x - aData + newData;
      });
    });
    var ak = tkhdAt(A, aAud[0]);
    odv.setUint16(ak.alt, 1);
    odv.setUint32(ak.o, ((A.u[ak.o] & 0xff) << 24) | ((A.u32(ak.o) & 0xffffff) | 0x000003));
    odv.setUint32(nextAt, newId + 1);
    var mDurAt = mv + (A.mvV1 ? 24 : 16);
    setDur(odv, mDurAt, A.mvV1, Math.max(getDur(A.dv, mDurAt, A.mvV1), bDur));
    if (A.moov.h !== 8) throw new Error("merge: a 64-bit moov header");
    odv.setUint32(A.moov.o, A.moov.s + Tb);
    /* the mdat: A's data, then B's */
    if (hdr === 8) { odv.setUint32(newMdat, 8 + dataLen); out.set([0x6d, 0x64, 0x61, 0x74], newMdat + 4); }
    else { odv.setUint32(newMdat, 1); out.set([0x6d, 0x64, 0x61, 0x74], newMdat + 4);
           odv.setUint32(newMdat + 8, Math.floor((16 + dataLen) / 4294967296)); odv.setUint32(newMdat + 12, (16 + dataLen) >>> 0); }
    out.set(A.u.subarray(aData, aEnd), newData);
    out.set(B.u.subarray(bData, bEnd), newData + (aEnd - aData));
    out.set(A.u.subarray(aEnd), newData + dataLen);
    return out;
  }
  var RecSurround = { prepare: prepare, plan: plan, au: au, interleave: interleave, merge: merge };
  if (typeof module !== "undefined" && module.exports) module.exports = RecSurround;
  else root.RecSurround = RecSurround;
})(typeof self !== "undefined" ? self : this);
