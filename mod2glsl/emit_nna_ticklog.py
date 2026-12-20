#!/usr/bin/env python3
"""Emit a MIKIT_TICKLOG-format per-tick per-voice CSV from render_pcm.py's
EAR-CORRECT segment stream (mod_player voices + NNA), so bake_nna.py can bake an
ear-correct NNA blob — REPLACING the mikIT-sourced stream that mis-rendered
jeff.it (mikIT vs render_pcm: env-corr 0.52 / spec 0.56; render_pcm == the
user-ear-confirmed jeff_rawpcm/pyit/primary render).

Why this maps cleanly onto the existing blob/replay (all verified on JEFF93):
  - every render_pcm tick_state spans exactly ONE 848-sample tick (span==1 for
    100% of states) -> one record per (segment, state).
  - every segment starts at sample-pos 0 (NNA "continue" ghosts included) -> each
    onset is kick=1/phase-0, so bake()'s validated int-step phase accumulator is
    reused UNCHANGED (cur=0; bake ignores cur for kick voices).
  - tick grid snapped to exactly 848 samples (render_pcm uses 848.077 = tps 52.0);
    the 0.01% tempo delta is inaudible and lands every onset on a blob-tick
    boundary -> zero onset jitter, no sub-tick phase to store.

vol/pan: render_pcm vol is a float multiplier in [0,1] (Vmax==1.0, verified); the
blob stores 8-bit vol with GLSL gain = vol/4096, so vol8 = round(vol*255) makes the
RELATIVE mix exact (global level = render_pcm * 255/4096 ~= 0.062x, no clip).
pan8 = clamp(round(pan*256), 0, 255).

Size: 4 MB PNG caps records. We truncate each segment's TRAILING sub-threshold
states (vol8 < vol_min) — never mid-segment (a gap would delete bake's per-ch phase
track and re-seed phase=0 -> restart click). Raise vol_min until the blob fits."""
import sys, os, csv
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mod_player as mp, mikit_engine as me, render_pcm as R   # noqa: E402
import nna_replay as _nr
import bake_nna as _bn

try:                                   # shared render rate (--mixrate 44|48)
    import mixrate as _mixrate
    SR = _mixrate.SR()
except Exception:
    SR = 44100
TS = 848  # default (bpm 130); overridden per-song from initial tempo


def _ts_from_bpm(bpm):
    """IT timing: bpm n → 2n/5 ticks/sec → SR/(2n/5) samples/tick.
    mikIT computes this with INTEGER division — mdrv_mix.cpp WriteSamples:
    `tickleft=(125L*frequency)/(50L*bpm)` — i.e. FLOOR, not round (bpm 108 →
    1020, not 1021). round() drifted the blob grid +1 sample/tick vs the
    oracle (44 ms at 45 s @ bpm 108) and dragged envelope corr to ~0.79."""
    return max(1, (125 * SR) // (50 * bpm))


def emit(src, out_csv, vol_min=1):
    fmt = mp.detect_module_format(src).lower()
    assert fmt == 'it', f"IT-only for now (got {fmt})"
    player = me.load_it_native(src)
    _bn.TICKLEN = None
    # ---- derive TS from song's actual bpm so playback isn't slowed (jeff.it:
    # bpm 150 → TS 735, vs the legacy 848 = bpm 130 which played 15% too slow).
    # TS = the first tempo's tick: the CSV's samppos stays T*TS (a tick index
    # every reader divides back). Txx changes: the per-tick lengths go to
    # bake_nna.TICKLEN (below), which then times each tick by its own tempo.
    global TS
    init_bpm = getattr(player, 'initial_tempo', None) or 150
    TS = _ts_from_bpm(init_bpm)
    _nr.TICK_SAMP = TS
    _bn.TS = TS
    print(f"  TS = {TS} samples/tick  (bpm {init_bpm} → {SR/TS:.2f} ticks/sec)")
    segs = player.run()
    rows = []
    n_seg = n_trunc = n_silent = 0
    maxh = -1
    for seg_id, seg in enumerate(segs):
        st = seg.tick_states
        if not st:
            continue
        si = seg.sample_idx
        if si < 0 or si >= len(player.samples):
            continue
        vol8s = [min(255, max(0, int(round(float(s[2]) * 255.0)))) for s in st]
        last = -1
        for i, v8 in enumerate(vol8s):
            if v8 >= vol_min:
                last = i
        if last < 0:
            n_silent += 1
            continue
        if last < len(st) - 1:
            n_trunc += 1
        n_seg += 1
        maxh = max(maxh, si)
        # Oxx sample offset: the segment's first state carries samp_pos ==
        # trigger start offset (dt=0 at the kick tick), already 0-reset when
        # past sample end (mikIT mmod_it0.cpp:1157). Emit it as the kick row's
        # `current` (4096 fixed-point) so bake() starts the voice there —
        # dropping it played every offset note from phase 0 (303 Emulator:
        # 4,450 Oxx cells select filter variants inside an 80k-sample bank;
        # phase-0 playback lost the bass voices and ~2/3 of the level).
        cur0 = max(0, int(st[0][4])) * 4096
        for i in range(last + 1):
            s = st[i]
            T = int(s[0])
            pan8 = min(255, max(0, int(round(float(s[3]) * 256.0))))
            freq_i = max(0, int(round(float(s[1])))) & 0xFFFFFF
            # s[5]=filt_cutoff, s[6]=filt_reson (added by _snapshot_voice)
            fcut = int(s[5]) if len(s) > 5 else 127
            fres = int(s[6]) if len(s) > 6 else 0
            rows.append((T * TS, seg_id, si, 1 if i == 0 else 0, 1,
                         freq_i, vol8s[i], pan8, cur0 if i == 0 else 0,
                         fcut, fres))
    rows.sort(key=lambda r: (r[0], r[1]))
    with open(out_csv, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['samppos', 'ch', 'handle', 'kick', 'active',
                    'freq', 'vol', 'pan', 'current', 'fcut', 'fres'])
        w.writerows(rows)
    # mikIT's tick: (125*SR)//(50*bpm) with the tempo of THAT tick (mdrv_mix TickLen)
    ticklen = [_ts_from_bpm(int(b)) for b in (getattr(player, '_tick_tempos', None) or [])]
    if any(n != TS for n in ticklen):
        _bn.TICKLEN = {'csv': os.path.abspath(out_csv), 'bytes': os.path.getsize(out_csv),
                       'ts': TS, 'ticklen': ticklen}
        print(f"  tempo changes (Txx): {sum(n != TS for n in ticklen)} of {len(ticklen)} ticks "
              f"off {TS} samples, {min(ticklen)}..{max(ticklen)} -> {sum(ticklen) / SR:.3f} s "
              f"(one fixed tick: {len(ticklen) * TS / SR:.3f} s)")
    print(f"emitted {out_csv}: {len(rows)} records, {n_seg} segments kept "
          f"({n_trunc} tail-truncated, {n_silent} all-silent dropped), "
          f"maxhandle={maxh}, vol_min={vol_min}")
    return len(rows)


if __name__ == '__main__':
    src = sys.argv[1] if len(sys.argv) > 1 else 'JEFF93.IT'
    out = sys.argv[2] if len(sys.argv) > 2 else '/tmp/jeff_rpcm_tick.csv'
    vmin = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    emit(src, out, vmin)
