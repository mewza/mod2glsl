#!/usr/bin/env python3
"""surround51.py - a 7.1 + 5.1 render of a mod2glsl build: SONG_71.wav (8 ch float, FL FR FC LFE BL BR SL SR),
SONG_51.wav (6 ch float, L R C LFE Ls Rs) and SONG_mp3s51.mp3 (MP3 Surround 5.1). mod_player.py --mp3s51 calls it once
the build is done; it can also run on its own (see main()). Made 2026-12-14 for the user's "can mod2glsl render into 5.1
surround and save soundtrack as mp3s 5.1"; the 8-lane mixer of 23:05 for "use 8 channel mixer from surrealizer mod
player", "for mp4/adts 7.1 then better".

The mixer is Surrealizer's MOD playback (user: "like surrealizer's mod playback switched mixer pans w/ vbap pans").
Ported from /Users/demos/Documents/Surrealizer.Jul.6/mss/plugins/mod/mikIT:
  vbap8.h      pan -> azimuth (pan 0..1 -> -90..+90: hard L = the left side speaker), 2-D VBAP between ring neighbours
               (g1 ~ sin(span - phi), g2 ~ sin(phi), power 1), depth_gains (the position crossfaded to its mirror
               180 - az, renormalised with C counted once); ring BL SL FL C FR SR BR at -150 -90 -30 0 30 90 150
  mdrv_mix.cpp M2GDepth once per tick (sample depth + class prior + bed + released + age, the lead voice x0.3, the
               energy-weighted mean capped at 0.45, a 0.35 s glide, a new note starts at its target; IT surround,
               note pan 100 / S91, = depth 1), LaneAz (the Center Front kit: kick / snare centre, hat +-25 on the
               module's side, perc +-35 by sample, bells / fx behind), strings widened (|az| * 1.5 + 15),
               SetPairGains (pair halves at az -/+ 20)
  mmod_it0.cpp the depth census (rare / held / quiet / echoed parts behind, expressive and centred parts in front,
               long loud one-shots kept in front)
  stereo_fx.cpp the sample classifier (kick drum bass lead strings pad), with the bed test of mdrv_mix.cpp
Layouts (mix lanes, the default; the user's picks of 2026-12-14 23:05):
  7.1 = the 8 lanes as speakers: L FL -30, R FR +30, C 0 (vbap8.h's CL = CR = the C gain), side SL / SR -/+90, rear
        BL / BR -/+150. Each source's gains have power 1, C counted once.
  5.1 = the same lanes folded per source (L FL, R FR, C C, Ls SL + BL, Rs SR + BR), renormalised to that source's own
        power, so no source changes level with the layout (a coherent SL + BL sum would be up to +3 dB).
Switches (defaults first):
  mix lanes | ring     ring: the first mixer of 2026-12-14, VBAP straight onto the 5.1 ring C 0, L / R -/+30,
                       Ls / Rs -/+110 (no 7.1 file)
  level stereo | unit  stereo: each source at the power it has in the engine's stereo mix (all three engines pan
                       linearly: L (1 - p), R p, power (1 - p)^2 + p^2; --pseudo pair halves at 1 - p and p), so a voice's
                       level is the same in stereo, 7.1 and 5.1; unit: power 1 (Surrealizer's constant power;
                       --pseudo halves -3 dB each). ring + unit = the first mixer exactly
  hard 60 | 90         the ring mixer only. 60: a pan past +-45 degrees narrowed onto 45..60; 90: Surrealizer's law
  lfe off | surrendo   off: the LFE channel is silent, like Surrealizer's MOD VBAP mixer ("Silent, like MOD VBAP");
                       surrendo: Surrendo's bass management (LFE = the mains' mean below 120 Hz at +10 dB, the mains'
                       bins under 80 Hz x (f / 80)^4), surrendo.h apply_bass_management_and_lfe, on both layouts
  depth on | off       off: every voice at depth 0 (the rear speakers then carry only kit fx and widened strings)
  kit on | off         off: kit pieces keep the module's pans
  lfloor on | off      on: mp3s_enc codes L at least 23.5 dB under the loudest speaker. The format codes every level
                       against L within +-24 dB: with L silent (a song whose voices are all centred) C, Ls and Rs all stop
                       at +24 dB and decode equal (an all-centre IT: C 88 % -> 33 %, Ls / Rs 6 % -> 33 %; with the floor
                       86.5 % / 6.6 %). encode_51.sh of 2026-12-14 23:25 on has the floor itself (-l 1 = mp3s_enc
                       --lfloor 1, its default): passed as -l 1 / -l 0. An older encode_51.sh has none: there a one-line
                       mp3s_enc wrapper adds --steady 0.001 (steadySplit's L floor, no averaging)
One gain for both layouts: if a peak passes -1 dBFS, both files are turned down to -1 dBFS (100 % of the energy).
The audio is the build's own Sound tab, run on the CPU by sound_exec.py's glslang -> spirv-cross -> clang chain (its
text patched in memory: seven vec2 out per sample, a depth table on SSBO binding 2, several threads); the tab gets
the mixer in place of each engine's stereo mix site: the timeline engine (tlGetOutput), the pattern engine
(getChannelOutput's channel loop; its isSurr branch is mod2glsl's 3D widener pair, not the module's surround, so it
keeps its pan) and the IT NNA engine (bake_nna's record loop). The voice placement (pan, kit, strings) runs in the
shader from each voice's live pan, sample and rate; the depth (which needs every voice of a tick) comes from a Python
model on mikit_engine's tracker run, as a table per channel (or per NNA record).
Encoding: Surrealizer.Jul.6/exports/mp3_surround_20261213/encoder/encode_51.sh (sox + lame + mp3s_enc; no ffmpeg, no
Dolby) on the 5.1: the stereo downmix Lc = 0.63 (L + 0.71 C + 0.71 LFE + Ls) through LAME, plus the 5.1's own levels.
The 7.1 WAV is the input for a 7.1 AAC (MP4 / ADTS) encode, which is not made here.
Nothing here plays audio. Python: /opt/anaconda3/bin/python3 -I -B (numpy; scipy not needed).
"""
import math
import os
import re
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SPK = ('L', 'R', 'C', 'LFE', 'Ls', 'Rs')
CLS_KICK, CLS_DRUM, CLS_BASS, CLS_LEAD, CLS_STRINGS, CLS_PAD = range(6)
CLS_NAMES = ('kick', 'drum', 'bass', 'lead', 'strings', 'pad')
KIT_NONE, KIT_KICK, KIT_SNARE, KIT_HAT, KIT_PERC, KIT_FX = range(6)
KIT_NAMES = ('-', 'kick', 'snare', 'hat', 'perc', 'fx')
KPRIOR = (0.0, 0.0, 0.0, -0.05, 0.10, 0.20)          # mdrv_mix.cpp M2GDepth kPrior: kick drum bass lead strings pad
DEPTH_CAP = 0.45
GLIDE_S = 0.35
BLOCK = 128                                          # samples per depth-table cell (2.7 ms at 48 kHz)
DEFAULT_ENCODER = ('/Users/demos/Documents/Surrealizer.Jul.6/exports/mp3_surround_20261213/encoder/encode_51.sh')
DEFAULTS = dict(mix='lanes', level='stereo', hard=60, lfe='off', depth='on', kit='on', kbps=256, lfloor='on')


def log(msg):
    print(f"   [5.1] {msg}", flush=True)


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# 1. sample analysis: stereo_fx.cpp classify(), mdrv_mix.cpp bed test, kit_from_name()
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
def classify(x, sr, looped):
    """stereo_fx.cpp classify(): x = the sample in -1..1, sr = its C-5 rate. Returns (class, centroid / sr)."""
    x = np.asarray(x, np.float64)
    n = len(x)
    if n < 64:
        return CLS_LEAD, 0.0
    sr = float(sr) if sr and sr > 0 else 8363.0
    dur = n / sr
    W = int(max(16.0, math.floor(0.005 * sr)))
    m = (n // W) * W
    if m >= W:
        env = np.sqrt(np.mean(x[:m].reshape(-1, W) ** 2, axis=1))
    else:
        env = np.array([math.sqrt(float(np.mean(x * x)))])
    pk = max(1e-12, float(env.max()))
    hits = np.nonzero(env >= 0.8 * pk)[0]
    ia = int(hits[0]) if len(hits) else 0
    attack_ms = ia * W / sr * 1000.0
    h = len(env) // 2
    sus = float(np.sum(env[h:])) / max(1, len(env) - h) / pk
    end_lvl = float(env[-1]) / pk
    ns = min(n, 65536)
    win = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(ns) / (ns - 1)) if ns > 1 else np.ones(ns)
    sp = np.abs(np.fft.rfft(x[:ns] * win, ns))
    pw = sp * sp
    f = np.arange(len(sp)) * sr / ns
    tot = 1e-12 + float(pw.sum())
    centroid = float((f * pw).sum()) / tot
    lf_ratio = float(pw[f < 250.0].sum()) / tot
    med = float(np.partition(sp, len(sp) // 2)[len(sp) // 2])
    harmonic = float(sp.max()) / (med + 1e-12) > 25.0
    f0 = 0.0
    sn = min(n, 4096)
    if sn > 64:
        nf = 1 << (2 * sn - 1).bit_length()
        ac = np.fft.irfft(np.abs(np.fft.rfft(x[:sn], nf)) ** 2, nf)
        hi = min(2048, sn)
        if hi > 16:
            seg = ac[16:hi]
            best = 16 + int(np.argmax(seg))
            if float(seg.max()) > 0.25 * float(ac[0]):
                f0 = sr / best
    if not looped and dur < 1.0 and attack_ms < 20.0 and end_lvl < 0.25 and sus < 0.45:
        cls = CLS_KICK if (centroid < 700.0 and lf_ratio > 0.35) else CLS_DRUM
    elif harmonic and 0.0 < f0 < 130.0 and centroid < 900.0:
        cls = CLS_BASS
    elif looped and dur > 0.4 and (attack_ms > 40.0 or sus > 0.7):
        cls = CLS_STRINGS if (harmonic and centroid > 1200.0) else CLS_PAD
    elif looped and sus > 0.6:
        cls = CLS_PAD
    else:
        cls = CLS_LEAD
    return cls, centroid / sr


def bed_flag(x, ls, ll, cls):
    """mdrv_mix.cpp: a flat loop (8 chunks of the loop, min / max RMS >= 0.45) of a melodic class."""
    n = len(x)
    if not (ll > 2 and ls + ll <= n and ll >= 1024 and n >= 2048):
        return False
    ck = ll // 8
    e = []
    for k in range(8):
        seg = np.asarray(x[ls + k * ck: ls + (k + 1) * ck], np.float64)
        e.append(math.sqrt(float(np.sum(seg * seg)) / max(1, ck)) + 1e-9)
    return min(e) / max(e) >= 0.45 and cls >= CLS_LEAD


_KIT_WORDS = ((KIT_KICK, ("kick", "bassdrum", "bass drum", "bdrum", "kik", "bd")),
              (KIT_SNARE, ("snare", "snr", "clap", "rim", "sd")),
              (KIT_HAT, ("hihat", "hi-hat", "hi hat", "hat", "cymbal", "crash", "ride", "hh")),
              (KIT_PERC, ("tom", "conga", "bongo", "perc", "shaker", "tamb", "cowbell", "timbal", "cabasa", "guiro")),
              (KIT_FX, ("bell", "chime", "glock", "celest", "triangle", "gong", "sweep", "sfx", "fx")))


def _isalpha(c):
    return ('a' <= c <= 'z') or ('A' <= c <= 'Z')


def _name_has(n, w):
    lw = len(w)
    p = n.find(w)
    while p >= 0:
        if lw > 3:
            return True
        if (p == 0 or not _isalpha(n[p - 1])) and (p + lw >= len(n) or not _isalpha(n[p + lw])):
            return True
        p = n.find(w, p + 1)
    return False


def kit_from_name(name):
    """mdrv_mix.cpp kit_from_name(): the first word list (kick, snare, hat, perc, fx) with a word in the name."""
    if not name:
        return KIT_NONE
    n = ''.join(c.lower() if 'A' <= c <= 'Z' else c for c in str(name)[:63])
    for k, words in _KIT_WORDS:
        for w in words:
            if _name_has(n, w):
                return k
    return KIT_NONE


def sample_features(smps):
    """smps: list of dict(name, x (-1..1 or None), sr, ls, ll). Returns cls, cen, kit, bed lists (mdrv_mix.cpp: only a
    sample of 64+ frames is classified; shorter or empty ones stay lead / centroid 0 / no kit / no bed)."""
    cls, cen, kit, bed = [], [], [], []
    for s in smps:
        x = s.get('x')
        if x is None or len(x) < 64:
            cls.append(CLS_LEAD); cen.append(0.0); kit.append(KIT_NONE); bed.append(False)
            continue
        ls, ll = int(s.get('ls') or 0), int(s.get('ll') or 0)
        lp = ll > 2 and ls + ll <= len(x)
        c, ce = classify(x, s.get('sr') or 8363.0, lp)
        cls.append(c); cen.append(ce); kit.append(kit_from_name(s.get('name') or ''))
        bed.append(bed_flag(x, ls, ll, c))
    return cls, cen, kit, bed


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# 2. depth census: mmod_it0.cpp (rare / held / quiet / echoed parts behind; expressive / centred ones in front)
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
def census(pl, xm_rules=False):
    """Per sample (0-based, mikit index): the census depth 0..1 and its terms, from the orders walked once, rows
    straight (mmod_it0.cpp). pl = a mikit_engine ITPlayer (cells in IT terms: eff 1 = A)."""
    smps = pl.samples
    ins = pl.instruments
    ns, ni, npat = len(smps), len(ins), len(pl.patterns)
    st = [[0.0] * 6 for _ in range(ns)]                       # notes rows expr vol cen echo
    evs = [[] for _ in range(64)]
    openS, openR, insC = [0] * 64, [0] * 64, [0] * 64
    cpan = list(getattr(pl, 'channel_pan', []) or [])

    def ch_pan(ch):
        v = (cpan[ch] if ch < len(cpan) else 32) & 0x7F
        return v / 64.0 if v <= 64 else 0.5

    def pitch_fx(c):
        if not c.has_eff:
            return False
        if xm_rules:
            e = c.eff - 1
            return (e == 0 and c.par) or 1 <= e <= 6 or e == 0x21
        return c.eff in (5, 6, 7, 8, 10, 11, 12, 21)

    R = 0
    for p in pl.orders:
        if p < 0 or p >= npat:
            continue
        for row in pl.patterns[p]:
            for ch in range(min(64, len(row))):
                c = row[ch]
                if c.has_inst and 1 <= c.inst <= ni:
                    insC[ch] = c.inst
                on = c.has_note and c.note <= 119 and 1 <= insC[ch] <= ni
                off = c.has_note and c.note > 119
                if (on or off) and openS[ch]:
                    st[openS[ch] - 1][1] += R - openR[ch]
                    openS[ch] = 0
                if on:
                    n2s = ins[insC[ch] - 1].note_to_sample
                    smp = n2s[c.note] if 0 <= c.note < len(n2s) else 0
                    if 1 <= smp <= ns:
                        q = st[smp - 1]
                        v = int(getattr(smps[smp - 1], 'vol', 64) or 0)
                        if c.has_vol:
                            if xm_rules:
                                if 0x10 <= c.vol <= 0x50:
                                    v = c.vol - 0x10
                            elif c.vol <= 64:
                                v = c.vol
                        q[0] += 1
                        q[3] += v / 64.0
                        q[4] += 1.0 - 2.0 * abs(ch_pan(ch) - 0.5)
                        openS[ch], openR[ch] = smp, R
                        evs[ch].append((R, c.note, smp, v))
                if openS[ch] and pitch_fx(c):
                    st[openS[ch] - 1][2] += 1
            R += 1
    for ch in range(64):
        if openS[ch]:
            st[openS[ch] - 1][1] += R - openR[ch]
    for b in range(64):                                       # echo: b replays a's notes 1..8 rows later, quieter
        B = evs[b]
        if len(B) < 8:
            continue
        done = False
        for a in range(64):
            A = evs[a]
            if a == b or len(A) < 8:
                continue
            for d in range(1, 9):
                ia = hit = 0
                for (r, note, _smp, v) in B:
                    while ia < len(A) and A[ia][0] + d < r:
                        ia += 1
                    if ia < len(A) and A[ia][0] + d == r and A[ia][1] == note and A[ia][3] > v:
                        hit += 1
                if hit * 10 >= len(B) * 6:
                    for e in B:
                        st[e[2] - 1][5] += 1
                    done = True
                    break
            if done:
                break
    out, terms = [0.0] * ns, [None] * ns
    for si in range(ns):
        notes, rows, expr, vol, cen, echo = st[si]
        s = smps[si]
        if notes <= 0 or R <= 0 or int(getattr(s, 'length', 0) or 0) <= 0:
            continue
        rate, ln, vol = notes / R, rows / notes, vol / notes
        expr = min(1.0, expr / rows) if rows > 0 else 0.0
        cen, echo = cen / notes, echo / notes
        rare = max(0.0, min(1.0, (0.08 - rate) / 0.06))
        sus = max(0.0, min(1.0, (ln - 4.0) / 12.0))
        quiet = max(0.0, min(1.0, (0.6 - vol) / 0.4))
        dep = max(0.0, min(1.0, 0.55 * rare + 0.3 * sus + 0.2 * quiet + 0.7 * echo - 0.5 * expr - 0.15 * cen))
        c5 = float(getattr(s, 'c5speed', 0) or 0)
        if (not getattr(s, 'has_loop', False) and c5 > 0 and vol >= 0.6 and rate <= 0.02
                and float(getattr(s, 'length', 0) or 0) >= 1.5 * c5 and echo < 0.3):
            dep = min(dep, 0.1)                                # MIKIT_DEPTH_ONESHOT_FRONT: a recorded phrase stays in front
        out[si] = dep
        terms[si] = (rate, ln, vol, expr, cen, echo)
    return out, terms


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# 3. tracker model: mikit_engine run with each voice's release state, and M2GDepth once per tick
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
def load_player(modfile, fmt):
    """The same tracker run the build uses: mikit_engine's native loader, the archived XM player for XM."""
    import mikit_engine as me
    fmt = fmt.lower()
    if fmt == 'xm':
        import mod_player_archived as mpa
        return mpa.load_xm_native(modfile)
    fn = getattr(me, f'load_{fmt}_native', None)
    if fn is None:
        raise RuntimeError(f'no tracker model for {fmt.upper()} modules (MOD, S3M, XM and IT only: MPTM / SymMOD / MED / STM / MTM play as IT, M15 / NST / WOW as MOD)')
    return fn(modfile)


def run_with_flags(pl):
    """pl.run() with an instance wrapper on _snapshot_voice: per segment, per tick state, (released, surround).
    released = Surrealizer's VoiceSetRole: background || !keyon || dofade; surround = note pan 100 (IT S91)."""
    flags = {}
    orig = pl._snapshot_voice

    def snap(v, col):
        sid = pl._voice_seg_id.get(v.vid)
        seg = pl._voice_segs.get(sid) if sid is not None else None
        n0 = len(seg.tick_states) if seg is not None else 0
        orig(v, col)
        if seg is not None and len(seg.tick_states) > n0:
            rel = bool(getattr(v, 'background', False)) or not bool(getattr(v, 'keyon', True)) \
                or bool(getattr(v, 'dofade', False))
            sur = int(getattr(v, 'np', 32)) > 64
            flags.setdefault(id(seg), []).extend([(rel, sur)] * (len(seg.tick_states) - n0))

    pl._snapshot_voice = snap
    try:
        segs = pl.run()
    finally:
        try:
            del pl._snapshot_voice
        except AttributeError:
            pass
    out = []
    for seg in segs:
        f = flags.get(id(seg), [])
        n = len(seg.tick_states)
        out.append(f[:n] + [(False, False)] * max(0, n - len(f)))
    return segs, out


def xm_compact_remap(pl, segs):
    """bake_segments.bake_from_module's XM global -> compact sample remap (slot = instrument)."""
    g2c = {}
    for ii, it in enumerate(getattr(pl, 'instruments', []) or []):
        for g1 in set(getattr(it, 'note_to_sample', []) or []):
            if g1 > 0:
                g2c[g1 - 1] = ii
    for seg in segs:
        c = g2c.get(int(seg.sample_idx))
        if c is not None:
            seg.sample_idx = c


def m2g_depth(segs, flags, tick_s, cls, mdep, bed, use_depth=True):
    """mdrv_mix.cpp M2GDepth, once per tick: returns per segment an array of sdep (one per tick state)."""
    n_ticks = len(tick_s)
    by_tick = [[] for _ in range(n_ticks)]
    for si, seg in enumerate(segs):
        for k, s in enumerate(seg.tick_states):
            t = int(s[0])
            if 0 <= t < n_ticks:
                by_tick[t].append((si, k))
    sdep = [np.zeros(len(seg.tick_states), np.float32) for seg in segs]
    if not use_depth:
        return sdep
    nsm = len(cls)
    cur, age = {}, {}
    lead = None
    for t in range(n_ticks):
        act = by_tick[t]
        if not act:
            continue
        tsec = float(tick_s[t])
        glide = 1.0 - math.exp(-tsec / GLIDE_S)
        act.sort(key=lambda p: (segs[p[0]].voice_id, p[0]))
        ent = []
        lv, ld = 0.0, None
        for (si, k) in act:
            seg = segs[si]
            smp = int(seg.sample_idx)
            c = cls[smp] if 0 <= smp < nsm else CLS_LEAD
            lvl = min(1.0, max(0.0, float(seg.tick_states[k][2])))
            rel, sur = flags[si][k]
            mel = c >= CLS_LEAD
            ent.append([si, k, smp, c, lvl, rel, sur, mel, 0.0])
            if mel and not rel and lvl > lv:
                lv, ld = lvl, seg.voice_id
        if lead is not None and lead != ld:
            for e in ent:
                if segs[e[0]].voice_id == lead and not e[5] and e[7] and e[4] * 1.41 >= lv:
                    ld = lead
                    break
        lead = ld
        tot = sm = 0.0
        for e in ent:
            si, k, smp, c, lvl, rel, sur, mel = e[:8]
            age[si] = age.get(si, 0.0) + tsec
            d = 0.0
            if sur:
                d = 1.0
            elif mel:
                d = (mdep[smp] if 0 <= smp < nsm else 0.0) + KPRIOR[c] + (0.1 if (0 <= smp < nsm and bed[smp]) else 0.0)
                if rel:
                    d += 0.4
                d += 0.15 * max(0.0, min(1.0, (age[si] - 1.5) / 3.0))
                if segs[si].voice_id == lead:
                    d *= 0.3
            elif c == CLS_DRUM and rel:
                d = 0.15
            e[8] = max(0.0, min(1.0, d))
            w = lvl * lvl
            tot += w
            sm += w * e[8]
        kk = DEPTH_CAP / (sm / tot) if (tot > 0.0 and sm / tot > DEPTH_CAP) else 1.0
        for e in ent:
            si, k = e[0], e[1]
            s = e[8] if e[6] else e[8] * kk
            p = cur.get(si)
            v = s if p is None else p + (s - p) * glide
            cur[si] = v
            sdep[si][k] = v
    return sdep


def tick_seconds(pl):
    tt = np.asarray(getattr(pl, '_tick_tempos', None) or [125], np.float64)
    return 2.5 / np.maximum(tt, 1.0)


def channel_table(segs, sdep, tick_s, sr, n_samp, nch, block=BLOCK):
    """Depth per (channel, block of `block` samples): the depth of the newest voice on that channel at the block's
    start, held across ticks with no voice (timeline / pattern engines key the depth by channel)."""
    n_ticks = len(tick_s)
    t0 = np.concatenate([[0.0], np.cumsum(tick_s)])
    val = np.full((nch, n_ticks), np.nan, np.float32)
    own = np.full((nch, n_ticks), -1, np.int64)
    for si, seg in enumerate(segs):
        ch = int(seg.channel) & 0x1F if int(seg.channel) >= 0 else 31
        if ch >= nch:
            continue
        ticks = np.asarray([int(s[0]) for s in seg.tick_states], np.int64)
        ok = (ticks >= 0) & (ticks < n_ticks)
        ticks, dv = ticks[ok], sdep[si][ok]
        newer = own[ch, ticks] <= int(seg.start_tick)
        own[ch, ticks[newer]] = int(seg.start_tick)
        val[ch, ticks[newer]] = dv[newer]
    for ch in range(nch):                                     # hold the last voice's depth through silent ticks
        v = val[ch]
        idx = np.where(~np.isnan(v), np.arange(n_ticks), 0)
        np.maximum.accumulate(idx, out=idx)
        filled = v[idx]
        filled[np.isnan(filled)] = 0.0
        val[ch] = filled
    nb = n_samp // block + 2
    tb = np.arange(nb, dtype=np.float64) * block / float(sr)
    ti = np.clip(np.searchsorted(t0, tb, side='right') - 1, 0, n_ticks - 1)
    return np.ascontiguousarray(val[:, ti], np.float32), float(t0[-1])


def record_table(segs, sdep, csv_path, blob_path):
    """IT NNA engine: one depth per blob record, in bake_nna.bake()'s order (tick, then segment id); the records are
    the emit_nna_ticklog CSV rows, which come from the same mikit run as `segs`."""
    import csv as _csv
    with open(blob_path, 'rb') as f:
        hdr = struct.unpack('<8I', f.read(32))
    ts, n_rec = hdr[2], hdr[5]
    pos = {}
    out = []
    bad = 0
    with open(csv_path) as f:
        for r in _csv.DictReader(f):
            if not (int(r['kick']) or int(r['active'])):
                continue
            T = int(r['samppos']) // ts
            sid = int(r['ch'])
            if sid not in pos:
                seg = segs[sid] if 0 <= sid < len(segs) else None
                pos[sid] = {int(s[0]): k for k, s in enumerate(seg.tick_states)} if seg is not None else {}
            k = pos[sid].get(T)
            if k is None or int(r['handle']) != int(segs[sid].sample_idx):
                bad += 1
                out.append(0.0)
            else:
                out.append(float(sdep[sid][k]))
    if len(out) != n_rec:
        raise RuntimeError(f"NNA records: CSV {len(out)} vs blob {n_rec} - the tick log is not this build's")
    return np.asarray(out, np.float32), bad, ts


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# 4. GLSL: the 5.1 mixer and the engine patches
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
GLSL_HELPERS = r"""
// ===== surround51.py (mod2glsl --mp3s51): Surrealizer's MOD mix (mss/plugins/mod/mikIT vbap8.h, mdrv_mix.cpp LaneAz /
// SetPairGains / M2GDepth). S51_LANES 1: its 8 lanes, ring BL SL FL C FR SR BR at -150 -90 -30 0 30 90 150 (negative =
// left), out as 7.1, and the same lanes folded to 5.1 per source; S51_LANES 0: the 5.1 ring C 0, L/R -/+30, Ls/Rs -/+110.
#define S51_LANES @LANES@
#define S51_LEVEL @LEVEL@
#define S51_HARD60 @HARD60@
#define S51_KIT @KIT@
#define S51_NSMP @NSMP@
#define S51_NCH @NCH@
#define S51_NB @NB@
#define S51_B @B@
const int s51KitName[S51_NSMP] = int[](@KITS@);
const int s51Cls[S51_NSMP] = int[](@CLSS@);
const float s51Cen[S51_NSMP] = float[](@CENS@);
vec4 _s51A = vec4(0.0);          // 5.1: L R C Ls
float _s51B = 0.0;               // 5.1: Rs
vec4 _s71A = vec4(0.0);          // 7.1 = the 8 lanes: FL FR C SL (vbap8.h's CL = CR = the C speaker)
vec3 _s71B = vec3(0.0);          // 7.1 = the 8 lanes: SR BL BR
int _s51Smp = -1, _s51SmpK = -1; // pattern engine: sample index + rate of the note getChannelOutput played
float _s51Hz = 0.0, _s51HzK = 0.0;
void s51Scale(float k) { _s51A *= k; _s51B *= k; _s71A *= k; _s71B *= k; }

// vbap8.h gains(): the two ring neighbours around az, g1 ~ sin(span - phi), g2 ~ sin(phi), power 1.
// gA = FL FR C SL, gB = SR BL BR (vbap8.h puts the C gain on CL and CR alike: one speaker, counted once)
const float S8_D2R = 3.14159265358979 / 180.0;
void s8Gains(float az, out vec4 gA, out vec3 gB) {
    float a = az - 360.0 * floor((az + 150.0) / 360.0);        // vbap8.h: into [-150, 210)
    float a0 = 150.0, a1 = 210.0;
    int k = 6;
    if (a < -90.0)      { a0 = -150.0; a1 = -90.0; k = 0; }
    else if (a < -30.0) { a0 = -90.0;  a1 = -30.0; k = 1; }
    else if (a < 0.0)   { a0 = -30.0;  a1 = 0.0;   k = 2; }
    else if (a < 30.0)  { a0 = 0.0;    a1 = 30.0;  k = 3; }
    else if (a < 90.0)  { a0 = 30.0;   a1 = 90.0;  k = 4; }
    else if (a < 150.0) { a0 = 90.0;   a1 = 150.0; k = 5; }
    float span = (a1 - a0) * S8_D2R, phi = (a - a0) * S8_D2R;
    float g0 = sin(span - phi), g1 = sin(phi);
    float n = 1.0 / sqrt(g0 * g0 + g1 * g1);
    g0 *= n; g1 *= n;
    gA = vec4(0.0); gB = vec3(0.0);
    if (k == 0)      { gB.y = g0; gA.w = g1; }                  // BL SL
    else if (k == 1) { gA.w = g0; gA.x = g1; }                  // SL FL
    else if (k == 2) { gA.x = g0; gA.z = g1; }                  // FL C
    else if (k == 3) { gA.z = g0; gA.y = g1; }                  // C FR
    else if (k == 4) { gA.y = g0; gB.x = g1; }                  // FR SR
    else if (k == 5) { gB.x = g0; gB.z = g1; }                  // SR BR
    else             { gB.z = g0; gB.y = g1; }                  // BR BL
}
// vbap8.h depth_gains(): the position crossfaded toward its mirror (180 - az) by s, renormalised with C counted once
void s8Depth(float az, float s, out vec4 gA, out vec3 gB) {
    vec4 fA, rA; vec3 fB, rB;
    s8Gains(az, fA, fB);
    s8Gains((az >= 0.0) ? 180.0 - az : -180.0 - az, rA, rB);
    float c = cos(s * 1.5707963), d = sin(s * 1.5707963);
    gA = c * fA + d * rA; gB = c * fB + d * rB;
    float p = dot(gA, gA) + dot(gB, gB);
    float k = (p > 0.0) ? 1.0 / sqrt(p) : 0.0;
    gA *= k; gB *= k;
}
// one source on the 8 lanes: 7.1 = the lanes; 5.1 = the lanes folded (L FL, R FR, C C, Ls SL + BL, Rs SR + BR),
// renormalised per source to its own power, so a source split over SL and BL keeps its level in 5.1
void s8Add(float x, float az, float dep) {
    vec4 gA; vec3 gB;
    s8Depth(az, dep, gA, gB);
    _s71A += x * gA; _s71B += x * gB;
    vec4 f = vec4(gA.x, gA.y, gA.z, gA.w + gB.y);
    float fr = gB.x + gB.z;
    float p = dot(f, f) + fr * fr;
    float k = (p > 0.0) ? x / sqrt(p) : 0.0;
    _s51A += k * f; _s51B += k * fr;
}

// vbap8.h gains() on the 5.1 ring: the two neighbours around az, g1 ~ sin(span - phi), g2 ~ sin(phi), power 1
void s51Ring(float az, out vec4 gA, out float gB) {
    float a = az - 360.0 * floor((az + 110.0) / 360.0);        // [-110, 250)
    float a0 = 110.0, a1 = 250.0;
    if (a < -30.0)      { a0 = -110.0; a1 = -30.0; }
    else if (a < 0.0)   { a0 = -30.0;  a1 = 0.0; }
    else if (a < 30.0)  { a0 = 0.0;    a1 = 30.0; }
    else if (a < 110.0) { a0 = 30.0;   a1 = 110.0; }
    float span = radians(a1 - a0), phi = radians(a - a0);
    float g0 = sin(span - phi), g1 = sin(phi);
    float n = inversesqrt(g0 * g0 + g1 * g1);
    g0 *= n; g1 *= n;
    gA = vec4(0.0); gB = 0.0;
    if (a < -30.0)      { gA.w = g0; gA.x = g1; }              // Ls L
    else if (a < 0.0)   { gA.x = g0; gA.z = g1; }              // L C
    else if (a < 30.0)  { gA.z = g0; gA.y = g1; }              // C R
    else if (a < 110.0) { gA.y = g0; gB = g1; }                // R Rs
    else                { gB = g0; gA.w = g1; }                // Rs Ls
}
// vbap8.h depth_gains(): the front position crossfaded toward its mirror behind by s, power 1
void s51Depth(float az, float s, out vec4 gA, out float gB) {
    s51Ring(az, gA, gB);
    if (s <= 0.0) return;
    vec4 rA; float rB;
    s51Ring((az >= 0.0) ? 180.0 - az : -180.0 - az, rA, rB);
    float c = cos(s * 1.5707963), d = sin(s * 1.5707963);
    gA = c * gA + d * rA; gB = c * gB + d * rB;
    float p = dot(gA, gA) + gB * gB;
    float k = (p > 0.0) ? inversesqrt(p) : 0.0;
    gA *= k; gB *= k;
}
float s51Knee(float az) {                                      // --s51-hard 60: past +-45 deg onto 45..60
#if S51_HARD60
    float m = abs(az);
    if (m > 45.0) az = sign(az) * (45.0 + (min(m, 90.0) - 45.0) / 3.0);
#endif
    return az;
}
void s51Add(float x, float az, float dep) {
#if S51_LANES
    s8Add(x, az, dep);
#else
    vec4 gA; float gB;
    s51Depth(s51Knee(az), dep, gA, gB);
    _s51A += x * gA; _s51B += x * gB;
#endif
}
// mdrv_mix.cpp LaneAz (Center Front kit) + the strings widening; dep is overridden for kit pieces
float s51Az(float panR, int smp, float hz, inout float dep) {
    float p01 = clamp(panR, 0.0, 1.0);
    float az = (p01 * 2.0 - 1.0) * 90.0;
    if (smp < 0 || smp >= S51_NSMP) return az;
#if S51_KIT
    int k = s51KitName[smp];
    if (k == 0) {
        float fhz = s51Cen[smp] * hz;
        if (s51Cls[smp] == 0) k = 1;
        else if (s51Cls[smp] == 1) k = (fhz < 1200.0) ? 4 : ((fhz < 4500.0) ? 2 : 3);
    }
    if (k != 0) {
        float own = ((smp & 1) != 0) ? 1.0 : -1.0;
        float side = (p01 > 0.55) ? 1.0 : ((p01 < 0.45) ? -1.0 : own);
        if (k == 1 || k == 2) { dep = 0.0; return 0.0; }
        if (k == 3) { dep = 0.0; return side * 25.0; }
        if (k == 4) { dep = 0.0; return own * 35.0; }
        dep = 1.0; return ((p01 >= 0.5) ? 1.0 : -1.0) * 35.0;
    }
#endif
    if (s51Cls[smp] == 4) az = ((az < 0.0) ? -1.0 : 1.0) * min(90.0, abs(az) * 1.5 + 15.0);
    return az;
}
// one voice x (already x vol x ramp); sd = a --modal ORBAN side (+sd/2 at the left half, -sd/2 at the right).
// S51_LEVEL 1: the voice keeps the power it has in the engine's stereo mix (linear law: (1 - pan)^2 + pan^2)
void s51Mix(float x, float sd, float panR, int smp, float hz, float dep) {
    float d = dep;
    float az = s51Az(panR, smp, hz, d);
#if S51_LEVEL
    x *= sqrt((1.0 - panR) * (1.0 - panR) + panR * panR);
#endif
    s51Add(x, az, d);
    if (sd != 0.0) {
        s51Add(0.5 * sd, max(-90.0, az - 20.0), d);
        s51Add(-0.5 * sd, min(90.0, az + 20.0), d);
    }
}
// a --pseudo pair: halves at az -/+ 20, each -3 dB (SetPairGains); S51_LEVEL 1: at the stereo mix's 1 - pan and pan
void s51Pair(float xL, float xR, float panR, int smp, float hz, float dep) {
    float d = dep;
    float az = s51Az(panR, smp, hz, d);
#if S51_LEVEL
    float kL = 1.0 - panR, kR = panR;
#else
    float kL = 0.70710678, kR = 0.70710678;
#endif
    s51Add(kL * xL, max(-90.0, az - 20.0), d);
    s51Add(kR * xR, min(90.0, az + 20.0), d);
}
float s51DepCh(int ch, int ps) {                               // depth table per (channel, S51_B-sample block)
    if (ch < 0 || ch >= S51_NCH || ps < 0) return 0.0;
    int j = ps / S51_B;
    int b = ch * S51_NB;
    if (j >= S51_NB - 1) return s51Dep[b + S51_NB - 1];
    return mix(s51Dep[b + j], s51Dep[b + j + 1], float(ps - j * S51_B) / float(S51_B));
}
float s51DepRec(int r) { return (r >= 0 && r < S51_NB) ? s51Dep[r] : 0.0; }   // NNA engine: one per record
// ===== end surround51.py helpers =====
"""

MAIN51 = r"""
// ===== surround51.py: one sample, 7 vec2: the 7.1 (L R | C LFE | Lrs Rrs | Lss Rss = WAV FL FR FC LFE BL BR SL SR;
// zero with the 5.1-ring mixer), then the 5.1 (L R | C LFE | Ls Rs); the engine's own gain after its mix =====
void mainSound51(int samp, float time, out vec2 a, out vec2 b, out vec2 c, out vec2 d, out vec2 e, out vec2 f,
                 out vec2 g) {
    _s51A = vec4(0.0); _s51B = 0.0; _s71A = vec4(0.0); _s71B = vec3(0.0);
    @CORE@(samp, time);
    vec4 H = _s71A * (@POST@);
    vec3 J = _s71B * (@POST@);
    a = H.xy; b = vec2(H.z, 0.0); c = J.yz; d = vec2(H.w, J.x);
    vec4 A = _s51A * (@POST@);
    float B = _s51B * (@POST@);
    e = A.xy; f = vec2(A.z, 0.0); g = vec2(A.w, B);
}
"""
NOUT = 7                                                 # vec2 per sample: 4 for the 7.1, 3 for the 5.1
SPK71 = ('L', 'R', 'C', 'LFE', 'Lrs', 'Rrs', 'Lss', 'Rss')   # WAV order FL FR FC LFE BL BR SL SR (mask 0x63F)


def _fn_span(text, sig_re):
    """(start, end) of the first function whose signature matches sig_re (brace-matched), or None."""
    m = re.search(sig_re, text)
    if not m:
        return None
    i = text.find('{', m.end() - 1)
    depth = 0
    for j in range(i, len(text)):
        if text[j] == '{':
            depth += 1
        elif text[j] == '}':
            depth -= 1
            if depth == 0:
                return m.start(), j + 1
    return None


def _sub_in(text, span, old, new, count=1, regex=False):
    a, b = span
    body = text[a:b]
    if regex:
        body2, n = re.subn(old, new, body, count=0)
    else:
        n = body.count(old)
        body2 = body.replace(old, new)
    if n != count:
        raise RuntimeError(f"anchor found {n}x (expected {count}): {old[:70]!r}")
    return text[:a] + body2 + text[b:], (a, a + len(body2))


def detect_engine(common, sound):
    if 'NNA_REC' in common + sound and 'NNA_TICK_SAMP' in common + sound:
        return 'nna'
    m = re.search(r'#define\s+USE_TIMELINE_DSP\s+(\d)', common + sound)
    if m and m.group(1) == '1' and 'vec2 tlGetOutput(int playSamp)' in sound:
        return 'timeline'
    return 'pattern'


def patch_sound(common, sound, engine, tables):
    """Returns (common51, sound51): the 5.1 helpers at the head of Common, each stereo mix site of the engine
    replaced by the 5.1 mixer, and mainSound51 at the end of Sound. Raises when an anchor is missing."""
    notes = []
    core = 'mainSoundStereo' if 'vec2 mainSoundStereo(int samp, float time)' in sound else 'mainSound'
    post = '1.0'
    if engine == 'nna':
        core = '_vlcNrCore' if 'vec2 _vlcNrCore(int samp, float time)' in sound else 'mainSound'
        if core == '_vlcNrCore':
            notes.append('--vlc-nr: the 5.1 mix skips the noise-reduction average')
        sp = _fn_span(sound, r'vec2 ' + core + r'\(int samp, float time\)\s*\{')
        sound, sp = _sub_in(sound, sp, '        L += s * env * (g * (1.0 - pr));\n        R += s * env * (g * pr);\n',
                            '        s51Mix(s * env * g, 0.0, pr, handle, float(freq), s51DepRec(r));\n')
        sound, sp = _sub_in(sound, sp, '    return vec2(L, R) * 8.0;',
                            '    s51Scale(8.0);\n    return vec2(L, R) * 8.0;')
    elif engine == 'timeline':
        sp = _fn_span(sound, r'vec2 tlGetOutput\(int playSamp\)\s*\{')
        if sp is None:
            raise RuntimeError('tlGetOutput not found')
        body = sound[sp[0]:sp[1]]
        for need in ('smIdx', 'freq0', '_ch', 'panR', '_rmp'):
            if need not in body:
                raise RuntimeError(f'tlGetOutput has no {need}')
        dep = 's51DepCh(_ch, playSamp)'
        n = 0
        pairs = [('out_lr += s * vol * _rmp * vec2(1.0 - panR, panR) + vec2(0.5 * _sd, -0.5 * _sd);',
                  f's51Mix(s * vol * _rmp, _sd, panR, smIdx, freq0, {dep});'),
                 ('out_lr += vec2(s * (1.0 - panR), sR * panR) * vol * _rmp;',
                  f's51Pair(s * vol * _rmp, sR * vol * _rmp, panR, smIdx, freq0, {dep});'),
                 ('out_lr += s * vol * _rmp * vec2(1.0 - panR, panR);',
                  f's51Mix(s * vol * _rmp, 0.0, panR, smIdx, freq0, {dep});')]
        for old, new in pairs:
            c = sound[sp[0]:sp[1]].count(old)
            if c:
                sound, sp = _sub_in(sound, sp, old, new, count=c)
                n += c
        if n == 0 or 'out_lr +=' in sound[sp[0]:sp[1]]:
            raise RuntimeError('tlGetOutput: a stereo mix line is left unpatched')
        if '_sd, panR' in sound[sp[0]:sp[1]]:
            notes.append('--modal ORBAN side mixed as a pair around each voice')
        if 's51Pair(' in sound[sp[0]:sp[1]]:
            notes.append('--pseudo pairs: halves at az -/+ 20, -3 dB each')
        cp = _fn_span(sound, r'vec2 ' + core + r'\(int samp, float time\)\s*\{')
        sound, cp = _sub_in(sound, cp, 'vec2 _out = tlGetOutput(play_samp);',
                            'vec2 _out = tlGetOutput(play_samp); return _out;')
        if 'MASTER_GAIN' in common + sound:
            post = 'MASTER_GAIN'
    else:                                                     # the pattern engine
        gb = _fn_span(sound, r'float _gcoBody\(')
        if gb is None:
            gb = _fn_span(sound, r'float getChannelOutput\(int ch, float time, Position pos, float rowTime\)\s*\{')
        if gb is None:
            raise RuntimeError('no _gcoBody / getChannelOutput in Sound')
        m = re.search(r'\n([ \t]*)float freq = [^;]*;', sound[gb[0]:gb[1]])
        if m:
            at = gb[0] + m.end()
            sound = sound[:at] + ' _s51Smp = trigNote.instrument - 1; _s51Hz = freq;' + sound[at:]
            cur = 'float s_curr = _gcoBody(ch, pos, time, rowTime, trigPat, trigRow, trigNote, toneSlideTarget);'
            if sound.count(cur) == 1:
                sound = sound.replace(cur, '_s51Smp = -1; _s51Hz = 0.0; ' + cur +
                                      ' _s51SmpK = _s51Smp; _s51HzK = _s51Hz;')
            else:
                sound = sound.replace(' _s51Smp = trigNote.instrument - 1; _s51Hz = freq;',
                                      ' _s51SmpK = _s51Smp = trigNote.instrument - 1; _s51HzK = _s51Hz = freq;', 1)
                notes.append('pattern engine: sample taken at the last body call (no s_curr anchor)')
        else:
            notes.append('pattern engine: no `float freq` line - kit and strings placement off (pans only)')
        cp = _fn_span(sound, r'vec2 ' + core + r'\(int samp, float time\)\s*\{')
        mix_re = (r'if \(isSurr\) \{ surrL \+= s \* panL(?: \+ 0\.5 \* sd)?; surrR \+= s \* panR(?: - 0\.5 \* sd)?; \}'
                  r'\s*\n\s*else\s+\{ centL \+= s \* panL(?: \+ 0\.5 \* sd)?; centR \+= s \* panR(?: - 0\.5 \* sd)?; \}')
        body = sound[cp[0]:cp[1]]
        ms = list(re.finditer(mix_re, body))
        if len(ms) != 1:
            raise RuntimeError(f'pattern engine: channel mix found {len(ms)}x')
        sdv = 'sd' if '0.5 * sd' in ms[0].group(0) else '0.0'
        body = body[:ms[0].start()] + (f's51Mix(s, {sdv}, panR, _s51SmpK, _s51HzK, s51DepCh(ch, play_samp));') \
            + body[ms[0].end():]
        nf = 'centL *= normFactor; centR *= normFactor;'
        if body.count(nf) != 1:
            raise RuntimeError('pattern engine: normFactor lines not found once')
        body = body.replace(nf, nf + '\n    s51Scale(normFactor); return vec2(0.0);')
        sound = sound[:cp[0]] + body + sound[cp[1]:]
        if 'MASTER_GAIN' in common + sound:
            post = 'MASTER_GAIN'
    helpers = GLSL_HELPERS
    for k, v in tables.items():
        helpers = helpers.replace('@' + k + '@', str(v))
    main51 = MAIN51.replace('@CORE@', core).replace('@POST@', post)
    return helpers + common, sound + main51, notes


def glsl_tables(cls, cen, kit, nch, nb, hard, use_kit, block=BLOCK, lanes=True, level=True):
    n = max(1, len(cls))
    cls = list(cls) or [CLS_LEAD]
    cen = list(cen) or [0.0]
    kit = list(kit) or [KIT_NONE]
    return dict(LANES=1 if lanes else 0, LEVEL=1 if level else 0,
                HARD60=1 if int(hard) == 60 else 0, KIT=1 if use_kit else 0, NSMP=n, NCH=max(1, nch), NB=max(1, nb),
                B=block, KITS=','.join(str(int(k)) for k in kit), CLSS=','.join(str(int(c)) for c in cls),
                CENS=','.join(f'{float(c):.7f}' for c in cen))


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# 5. CPU executor: sound_exec.py's text, patched in memory (6 channels out, depth SSBO, threads)
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
DRIVER = r'''
_s51_png = ""
if _png_buf:
    _s51_png = f"""
    {{ FILE *fp = fopen("{_png_side}", "rb"); if (!fp) {{ fprintf(stderr, "no PNG bytes\\n"); return 1; }}
      png_.resize({len(_png_buf)}); for (size_t i = 0; i < png_.size(); ++i) {{ int b = fgetc(fp); if (b < 0) break; png_[i] = (uint32_t)b; }}
      fclose(fp); }}"""
driver = f"""
#include "spirv_cross/external_interface.h"
#include <glm/glm.hpp>
#include <vector>
#include <thread>
#include <cstdio>
#include <cstdint>
using namespace glm;
static std::vector<vec2> out_;
static std::vector<uint32_t> png_;
static std::vector<float> dep_;
static void run_range(unsigned g0, unsigned g1) {{
    auto *iface = spirv_cross_get_interface();
    auto *shader = iface->construct();
    void *optr = out_.data(); spirv_cross_set_resource(shader, 0, 0, &optr, sizeof(optr));
    void *pptr = png_.data(); if (!png_.empty()) spirv_cross_set_resource(shader, 0, 1, &pptr, sizeof(pptr));
    void *dptr = dep_.data(); spirv_cross_set_resource(shader, 0, 2, &dptr, sizeof(dptr));
    uvec3 ngrp({ngroups}u, 1u, 1u), wgid(0u, 0u, 0u);
    spirv_cross_set_builtin(shader, SPIRV_CROSS_BUILTIN_NUM_WORK_GROUPS, &ngrp, sizeof(ngrp));
    spirv_cross_set_builtin(shader, SPIRV_CROSS_BUILTIN_WORK_GROUP_ID, &wgid, sizeof(wgid));
    for (unsigned g = g0; g < g1; ++g) {{ wgid.x = g; iface->invoke(shader); }}
    iface->destruct(shader);
}}
int main() {{
    out_.resize((size_t){nsamples_padded} * @NOUT@);
    {_s51_png}
    {{ FILE *fd = fopen("@DEPFILE@", "rb"); if (!fd) {{ fprintf(stderr, "no depth table\\n"); return 1; }}
      fseek(fd, 0, SEEK_END); long nb = ftell(fd); fseek(fd, 0, SEEK_SET);
      dep_.resize((size_t)(nb / 4) + 1, 0.0f); if (nb > 0 && fread(dep_.data(), 4, (size_t)(nb / 4), fd) != (size_t)(nb / 4)) return 1;
      fclose(fd); }}
    const unsigned T = @THREADS@u;
    std::vector<std::thread> th;
    for (unsigned t = 0; t < T; ++t) {{
        unsigned g0 = (unsigned)((unsigned long long){ngroups} * t / T), g1 = (unsigned)((unsigned long long){ngroups} * (t + 1) / T);
        th.emplace_back(run_range, g0, g1);
    }}
    for (auto &x : th) x.join();
    FILE *f = fopen("@RAWFILE@", "wb");
    if (!f) return 1;
    fwrite(out_.data(), sizeof(vec2), (size_t){nsamples} * @NOUT@, f);
    fclose(f);
    fprintf(stderr, "rendered {nsamples} samples x @NFLT@ ch on %u thread(s)\\n", T);
    return 0;
}}
"""
'''


def patched_executor(se_path, work, threads, dep_file, raw_file, nout=NOUT):
    src = open(se_path).read()
    se_dir = os.path.dirname(os.path.abspath(se_path))
    src, n = re.subn(r'(?m)^ROOT = .*$', 'ROOT = ' + repr(se_dir), src, count=1)
    if n != 1:
        raise RuntimeError('sound_exec.py: ROOT line not found')
    src = src.replace('/tmp/', work.rstrip('/') + '/')
    nout = int(nout)
    outs = ', '.join(f'_o{k}' for k in range(nout))
    put = ' '.join(f'outSamples[gid * {nout}u + {k}u] = _o{k};' for k in range(nout))
    for old, new in (
            ('layout(std430, binding = 0) buffer OutBuf {{ vec2 outSamples[]; }};',
             'layout(std430, binding = 0) buffer OutBuf {{ vec2 outSamples[]; }};\n'
             'layout(std430, binding = 2) readonly buffer S51Buf {{ float s51Dep[]; }};'),
            ('    vec2 s = mainSound(samp, float(samp) / {float(SAMPLE_RATE)});\n    outSamples[gid] = s;',
             f'    vec2 {outs};\n    mainSound51(samp, float(samp) / {{float(SAMPLE_RATE)}}, {outs});\n    {put}')):
        if src.count(old) != 1:
            raise RuntimeError(f'sound_exec.py anchor missing: {old[:60]!r}')
        src = src.replace(old, new)
    m = re.search(r'(?m)^drv_path = f"', src)
    if not m:
        raise RuntimeError('sound_exec.py: drv_path line not found')
    drv = DRIVER.replace('@DEPFILE@', dep_file).replace('@RAWFILE@', raw_file).replace('@THREADS@', str(int(threads)))
    drv = drv.replace('@NOUT@', str(nout)).replace('@NFLT@', str(2 * nout))
    src = src[:m.start()] + drv + '\n' + src[m.start():]
    cut = src.find('# convert raw f32 stereo -> 16-bit WAV')
    if cut < 0:
        raise RuntimeError('sound_exec.py: WAV tail anchor not found')
    src = src[:cut] + f'print("surround51: raw {2 * nout}-channel render done")\n'
    return src


def audio_playing():
    try:
        r = subprocess.run(['pmset', '-g', 'assertions'], capture_output=True, text=True, timeout=10)
        return 'audio-playing' in r.stdout.lower()
    except Exception:
        return False


def render51(common51, sound51, png, dep, sr, secs, se_path, threads=None, keep=None, nout=NOUT, raw_to=None):
    """Runs the patched tabs; returns float32 [n, 2 * nout]: the 7.1 (FL FR FC LFE BL BR SL SR) then the 5.1
    (L R C LFE Ls Rs). raw_to: the raw render is moved there and returned memory-mapped (no RAM copy)."""
    work = tempfile.mkdtemp(prefix='s51_')
    try:
        b = 's51'
        open(os.path.join(work, f'{b}_common.glsl'), 'w').write(common51)
        open(os.path.join(work, f'{b}_sound.glsl'), 'w').write(sound51)
        if png and os.path.exists(png):
            shutil.copyfile(png, os.path.join(work, f'{b}_player_data.png'))
        dep_file = os.path.join(work, 's51_depth.f32')
        np.asarray(dep, np.float32).tofile(dep_file)
        raw = os.path.join(work, 's51_out.raw')
        playing = audio_playing()
        if threads is None:
            threads = int(os.environ.get('S51_THREADS') or 0) or (2 if playing else max(1, min(8, (os.cpu_count() or 4) - 2)))
        if playing:
            threads = min(threads, 2)
        script = os.path.join(work, 'sound_exec_s51.py')
        open(script, 'w').write(patched_executor(se_path, work, threads, dep_file, raw, nout))
        env = dict(os.environ, FORCE_SR=str(int(sr)), SE_TABS=work)
        cmd = [sys.executable, '-B', script, b, f'{secs:.3f}']
        if playing:
            cmd = ['nice', '-n', '19'] + cmd
        log(f"rendering {secs:.1f} s at {sr} Hz on {threads} thread(s){' (audio is playing: nice 19)' if playing else ''} ...")
        t0 = time.time()
        r = subprocess.run(cmd, cwd=work, env=env, capture_output=True, text=True)
        if r.returncode != 0 or not os.path.exists(raw):
            tail = (r.stdout + '\n' + r.stderr).strip().splitlines()[-25:]
            raise RuntimeError('5.1 render failed:\n      ' + '\n      '.join(tail))
        n = int(float(f'{secs:.3f}') * sr)
        nf = os.path.getsize(raw) // 4
        if nf != n * 2 * nout:
            raise RuntimeError(f'5.1 render: {nf} floats, expected {n * 2 * nout}')
        log(f"rendered in {time.time() - t0:.1f} s")
        if raw_to:
            shutil.move(raw, raw_to)
            return np.memmap(raw_to, np.float32, 'r', shape=(n, 2 * nout))
        return np.fromfile(raw, np.float32).reshape(n, 2 * nout)
    finally:
        if keep:
            os.makedirs(keep, exist_ok=True)
            for f in os.listdir(work):
                if not f.endswith(('.o', '.raw', '.png', '.png_bytes')):
                    shutil.copy(os.path.join(work, f), os.path.join(keep, f))
        shutil.rmtree(work, ignore_errors=True)


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# 6. LFE, WAV, encode, report
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
MAINS51, MAINS71 = (0, 1, 2, 4, 5), (0, 1, 2, 4, 5, 6, 7)        # the channels other than the LFE (index 3)


def lfe_surrendo(x, sr, mains=MAINS51, frame=4096):
    """surrendo.h apply_bass_management_and_lfe on the mains: LFE = their mean below 120 Hz x 3.162 (+10 dB),
    each main's bins at or under 80 Hz x (f / 80)^4. sqrt-Hann STFT, 50 % overlap (perfect reconstruction).
    x: [n, ch] with the LFE at index 3 (5.1: L R C LFE Ls Rs; 7.1: FL FR FC LFE BL BR SL SR)."""
    n, ch = x.shape
    hop = frame // 2
    win = np.sqrt(0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(frame) / frame))
    pad = np.zeros((n + 2 * frame, ch), np.float64)
    pad[frame:frame + n] = x
    out = np.zeros_like(pad)
    f = np.fft.rfftfreq(frame, 1.0 / sr)
    lo = f < 120.0
    hp = np.where(f <= 80.0, (f / 80.0) ** 4, 1.0)
    mains = list(mains)
    for s in range(0, pad.shape[0] - frame + 1, hop):
        seg = pad[s:s + frame] * win[:, None]
        X = np.fft.rfft(seg[:, mains], axis=0)
        lfe = np.where(lo, X.mean(axis=1) * 3.16227766, 0.0)
        Y = X * hp[:, None]
        out[s:s + frame, mains] += np.fft.irfft(Y, frame, axis=0) * win[:, None]
        out[s:s + frame, 3] += np.fft.irfft(lfe, frame) * win
    return out[frame:frame + n].astype(np.float32)


def write_wav(path, x, sr, mask, gain=1.0, chunk=1 << 20):
    """IEEE float WAV (WAVE_FORMAT_EXTENSIBLE) of x [n, ch] (an array or a memmap view), written in chunks, each
    sample x float32(gain). mask 0x3F = 5.1 FL FR FC LFE BL BR (L R C LFE Ls Rs); 0x63F = 7.1 FL FR FC LFE BL BR SL SR."""
    n, ch = x.shape
    nbytes = n * ch * 4
    fmt = struct.pack('<HHIIHHHHIH14s', 0xFFFE, ch, int(sr), int(sr) * ch * 4, ch * 4, 32, 22, 32, int(mask),
                      3, b'\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71')
    fact = struct.pack('<I', n)
    g = np.float32(gain)
    with open(path, 'wb') as f:
        f.write(b'RIFF' + struct.pack('<I', 4 + 8 + len(fmt) + 8 + len(fact) + 8 + nbytes) + b'WAVE')
        f.write(b'fmt ' + struct.pack('<I', len(fmt)) + fmt)
        f.write(b'fact' + struct.pack('<I', len(fact)) + fact)
        f.write(b'data' + struct.pack('<I', nbytes))
        for a in range(0, n, chunk):
            blk = np.ascontiguousarray(x[a:a + chunk], np.float32)
            if gain != 1.0:
                blk = blk * g
            f.write(blk.astype('<f4', copy=False).tobytes())


def scan(x, chunk=1 << 20):
    """(peak, per-channel energy, all finite?) of x [n, ch], in chunks (a memmap view stays on disk)."""
    pk, e, ok = 0.0, np.zeros(x.shape[1]), True
    for a in range(0, x.shape[0], chunk):
        b = np.asarray(x[a:a + chunk], np.float64)
        if b.size:
            ok = ok and bool(np.all(np.isfinite(b)))
            pk = max(pk, float(np.max(np.abs(b))))
            e += np.sum(b * b, axis=0)
    return pk, e, ok


def shares(x):
    e = np.sum(np.asarray(x, np.float64) ** 2, axis=0)
    tot = float(e.sum()) or 1.0
    return [100.0 * float(v) / tot for v in e], tot


def shares_of(e):
    tot = float(np.sum(e)) or 1.0
    return [100.0 * float(v) / tot for v in e]


def db(v):
    return 20.0 * math.log10(max(float(v), 1e-12))


def encoder_has_lfloor(enc):
    """encode_51.sh of 2026-12-14 23:25 on takes -l 0|1 (mp3s_enc --lfloor: L coded at least 23.5 dB under the loudest
    speaker, default on). Older ones have no floor of their own: there a one-line mp3s_enc wrapper adds --steady 0.001."""
    try:
        txt = open(enc, encoding='utf-8', errors='replace').read()
    except OSError:
        return False
    m = re.search(r'getopts\s+"([^"]*)"', txt)
    return bool(m and 'l:' in m.group(1))


def encode(wav, out_mp3, sr, kbps, encoder=None, keep=None, lfloor=True):
    enc = encoder or os.environ.get('MP3S51_ENCODER') or DEFAULT_ENCODER
    if not os.path.exists(enc):
        raise RuntimeError(f'encoder not found: {enc} (set MP3S51_ENCODER)')
    for tool in ('sox', 'lame'):
        if not shutil.which(tool) and not os.path.exists(f'/opt/homebrew/bin/{tool}'):
            raise RuntimeError(f'{tool} not on PATH (the encoder needs sox and lame)')
    work = tempfile.mkdtemp(prefix='s51enc_')
    try:
        ob = os.path.join(work, 'song')
        env = dict(os.environ)
        env['PATH'] = env.get('PATH', '') + ':/opt/homebrew/bin:/usr/local/bin'
        native = encoder_has_lfloor(enc)
        args = ['bash', enc, '-b', str(int(kbps)), '-r', str(int(sr))]
        if native:                                            # the encoder's own L floor (-l 1 is its default)
            args += ['-l', '1' if lfloor else '0']
        elif lfloor:                                          # older encode_51.sh runs $MP3S_ENC: a one-line wrapper adds the floor
            u = os.uname()
            real = env.get('MP3S_ENC') or os.path.join(os.path.dirname(os.path.abspath(enc)), 'build',
                                                       f'{u.sysname}-{u.machine}', 'mp3s_enc')
            if not os.access(real, os.X_OK):
                raise RuntimeError(f'mp3s_enc not found: {real} (make it in the encoder folder, or set MP3S_ENC)')
            wrap = os.path.join(work, 'mp3s_enc_lfloor.sh')
            with open(wrap, 'w') as f:
                f.write('#!/bin/bash\n# surround51.py --s51-lfloor on: L coded at least 23.5 dB under the loudest speaker '
                        '(steadySplit; --steady 0.001 = 0.08 granule, no averaging)\nexec ' + shlex.quote(real)
                        + ' "$@" --steady 0.001\n')
            os.chmod(wrap, 0o755)
            env['MP3S_ENC'] = wrap
        r = subprocess.run(args + [wav, ob], capture_output=True, text=True, env=env, cwd=work)
        if r.returncode != 0 or not os.path.exists(ob + '.mp3'):
            raise RuntimeError('encode_51.sh failed:\n      ' + '\n      '.join((r.stdout + r.stderr).strip().splitlines()[-12:]))
        rep = open(ob + '.txt').read() if os.path.exists(ob + '.txt') else ''
        if lfloor and not native:
            rep = re.sub(r'(?m)^(\s*)speaker split held steady \(--steady 0\.00 s.*$',
                         r'\1L floor: L coded at least 23.5 dB under the loudest speaker (--steady 0.001: no averaging)', rep)
        shutil.move(ob + '.mp3', out_mp3)
        if keep:
            os.makedirs(keep, exist_ok=True)
            for suf in ('.down.mp3', '.txt'):
                if os.path.exists(ob + suf):
                    shutil.copy(ob + suf, os.path.join(keep, os.path.basename(out_mp3)[:-4] + suf))
        return rep
    finally:
        shutil.rmtree(work, ignore_errors=True)


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# 7. one 5.1 build: model + patch + render + files
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
def _tab_num(text, name):
    m = re.search(r'#define\s+' + name + r'\s+\(?([0-9.]+)', text)
    return float(m.group(1)) if m else 0.0


def song_seconds(common, sound, sr, engine):
    t = common + '\n' + sound
    intro = _tab_num(t, 'INTRO_SILENCE_S')
    if engine == 'nna':
        return _tab_num(t, 'NNA_N_TICKS') * _tab_num(t, 'NNA_TICK_SAMP') / float(sr)
    tt, tps = _tab_num(t, 'TOTAL_TICKS'), _tab_num(t, 'TICKS_PER_SEC')
    if tt and tps:
        return tt / tps + intro
    ps = _tab_num(t, 'PNG_SONG_SAMPS')
    return ps / float(sr) + intro if ps else 0.0


def build51(req):
    """req: dict(modfile, fmt, tabs (dir), base, out_dir, name, sr, samples (list of dict name x sr ls ll, in the GLSL
    sample order), hard, lfe, depth, kit, kbps, secs (0 = whole song), threads, keep, encoder, se_path, nna_csv,
    nna_blob). Returns the paths written."""
    t_all = time.time()
    tabs, base = req['tabs'], req['base']
    common = open(os.path.join(tabs, f'{base}_shadertoy_common.glsl')).read()
    sound = open(os.path.join(tabs, f'{base}_shadertoy_sound.glsl')).read()
    png = os.path.join(tabs, f'{base}_player_data.png')
    sr = int(req['sr'])
    engine = req.get('engine') or detect_engine(common, sound)
    fmt = req['fmt'].lower()
    mix = str(req.get('mix') or DEFAULTS['mix'])
    level = str(req.get('level') or DEFAULTS['level'])
    log(f"{os.path.basename(req['modfile'])}: {engine} engine, {sr} Hz; mixer {mix}"
        + (' (8 lanes -> 7.1 + 5.1 fold)' if mix == 'lanes' else f" (5.1 ring, hard pans {req['hard']})")
        + f", level {level}, LFE {req['lfe']}, depth {req['depth']}, kit {req['kit']}, L floor {req.get('lfloor', 'on')}")
    # ── the tracker model and the per-sample tables (sample index = the shader's) ──
    pl = load_player(req['modfile'], fmt)
    xm = fmt == 'xm'
    segs, flags = run_with_flags(pl)
    if xm:
        xm_compact_remap(pl, segs)
    tick_s = tick_seconds(pl)
    gcls, gcen, gkit, gbed = sample_features(req['samples'])           # the shader's sample order (the GLSL tables)
    msmp = req.get('model_samples')
    if msmp is not None and msmp is not req['samples']:                # IT on the pattern engine: mikit's order differs
        mcls, _mc, _mk, mbed = sample_features(msmp)
    else:
        msmp, mcls, mbed = req['samples'], gcls, gbed
    cdep, cterms = census(pl, xm_rules=False)                # mikit's XM loader writes IT cells (IT volume column, IT letters)
    if xm:                                                    # census is in global sample space: carry to compact
        g2c = {}
        for ii, it in enumerate(getattr(pl, 'instruments', []) or []):
            for g1 in set(getattr(it, 'note_to_sample', []) or []):
                if g1 > 0:
                    g2c.setdefault(g1 - 1, ii)
        cc = [0.0] * len(gcls)
        for g, c in g2c.items():
            if c < len(cc) and g < len(cdep):
                cc[c] = max(cc[c], cdep[g])
        cdep = cc
    mdep = list(cdep) + [0.0] * max(0, len(mcls) - len(cdep))
    use_depth = str(req['depth']) != 'off'
    sdep = m2g_depth(segs, flags, tick_s, mcls, mdep, mbed, use_depth)
    secs = float(req.get('secs') or 0) or song_seconds(common, sound, sr, engine)
    if secs <= 0:
        raise RuntimeError('song length not found in the tabs')
    n_samp = int(secs * sr)
    if engine == 'nna':
        dep, bad, ts = record_table(segs, sdep, req['nna_csv'], req['nna_blob'])
        nch, nb = 1, len(dep)
        if bad:
            log(f"note: {bad} NNA record(s) not matched to the model (depth 0 there)")
    else:
        nch = max([int(s.channel) & 0x1F for s in segs if int(s.channel) >= 0] + [0]) + 1
        if any(int(s.channel) < 0 for s in segs):
            nch = 32
        dep, model_len = channel_table(segs, sdep, tick_s, sr, n_samp, nch)
        nb = dep.shape[1]
        drift = model_len - (song_seconds(common, sound, sr, engine) - _tab_num(common + sound, 'INTRO_SILENCE_S'))
        if abs(drift) > 0.5:
            log(f"note: the tracker model's song is {model_len:.2f} s, the build's {secs:.2f} s "
                f"(depth timing may drift by up to {abs(drift):.2f} s)")
    tables = glsl_tables(gcls, gcen, gkit, nch, nb, req['hard'], str(req['kit']) != 'off',
                         lanes=mix == 'lanes', level=level == 'stereo')
    common51, sound51, notes = patch_sound(common, sound, engine, tables)
    for nt in notes:
        log('note: ' + nt)
    # ── a summary of the placement inputs ──
    used = sorted({int(s.sample_idx) for s in segs if 0 <= int(s.sample_idx) < len(mcls)})
    lines = []
    for i in used[:64]:
        nm = (msmp[i].get('name') or '').strip()[:22] if i < len(msmp) else ''
        kk = kit_from_name(nm) if msmp is not req['samples'] else gkit[i]
        lines.append(f"{i + 1:3d} {nm:<22} {CLS_NAMES[mcls[i]]:<7} kit {KIT_NAMES[kk]:<5} "
                     f"census {mdep[i] if i < len(mdep) else 0:.2f}{' bed' if mbed[i] else ''}")
    log('samples (index name class kit census-depth):\n          ' + '\n          '.join(lines))
    # ── render: one pass writes the 7.1 (8 lanes) and the 5.1 ──
    lanes = mix == 'lanes'
    rwork = tempfile.mkdtemp(prefix='s51mix_')
    try:
        x = render51(common51, sound51, png, dep, sr, secs, req['se_path'], req.get('threads'), req.get('keep'),
                     raw_to=os.path.join(rwork, 'mix.f32'))
        x71, x51 = x[:, 0:8], x[:, 8:14]
        lfe_mode = str(req['lfe'])
        if lfe_mode == 'surrendo':
            x51 = lfe_surrendo(np.asarray(x51, np.float32), sr, MAINS51)
            if lanes:
                x71 = lfe_surrendo(np.asarray(x71, np.float32), sr, MAINS71)
        pk51, e51, ok51 = scan(x51)
        pk71, e71, ok71 = scan(x71) if lanes else (0.0, np.zeros(8), True)
        if not (ok51 and ok71):
            raise RuntimeError('5.1 / 7.1 render has NaN / Inf samples')
        pk = max(pk51, pk71)
        gain_db = 0.0
        if pk > 10 ** (-1.0 / 20.0):                          # one gain for both layouts
            gain_db = -1.0 - db(pk)
        gain = float(np.float32(10 ** (gain_db / 20.0))) if gain_db else 1.0
        sh, sh71 = shares_of(e51), shares_of(e71)
        os.makedirs(req['out_dir'], exist_ok=True)
        wav71 = os.path.join(req['out_dir'], f"{req['name']}_71.wav")
        wav = os.path.join(req['out_dir'], f"{req['name']}_51.wav")
        mp3 = os.path.join(req['out_dir'], f"{req['name']}_mp3s51.mp3")
        for pth in ((wav71,) if lanes else ()) + (wav, mp3):
            if os.path.exists(pth):
                log(f"replacing the earlier {pth}")
        gtxt = f", turned down {gain_db:.2f} dB (100 % of the energy) to -1 dBFS" if gain_db else ''
        if lanes:
            write_wav(wav71, x71, sr, 0x63F, gain)
            log(f"wrote {wav71} ({os.path.getsize(wav71) / 1e6:.1f} MB, {secs:.1f} s, 7.1 FL FR FC LFE BL BR SL SR)")
            log('7.1 energy share per speaker: ' + '  '.join(f'{SPK71[i]} {sh71[i]:.1f} %' for i in range(8))
                + f"   peak {db(pk71):+.2f} dBFS" + gtxt)
        write_wav(wav, x51, sr, 0x3F, gain)
        log(f"wrote {wav} ({os.path.getsize(wav) / 1e6:.1f} MB, {secs:.1f} s"
            + (", the 8 lanes folded per source)" if lanes else ", the 5.1-ring mixer)"))
        log('5.1 energy share per speaker: ' + '  '.join(f'{SPK[i]} {sh[i]:.1f} %' for i in range(6))
            + f"   peak {db(pk51):+.2f} dBFS" + gtxt)
        del x, x71, x51
    finally:
        shutil.rmtree(rwork, ignore_errors=True)
    res = dict(wav=wav, wav71=wav71 if lanes else None, mp3=None, shares=sh, shares71=sh71 if lanes else None,
               peak_db=db(pk), gain_db=gain_db, engine=engine)
    if req.get('encode', True):
        try:
            rep = encode(wav, mp3, sr, req.get('kbps', 256), req.get('encoder'), req.get('keep'),
                         lfloor=str(req.get('lfloor', 'on')) != 'off')
        except RuntimeError as e:                             # no encoder here: the WAVs are the result
            log(f"MP3 Surround NOT made: {e}")
            log(f"the 5.1 WAV is kept: {wav}")
            log(f"done in {time.time() - t_all:.1f} s")
            return res
        for l in rep.strip().splitlines():
            log('encoder: ' + l)
        m = re.search(r'energy shares as coded: L (\d+)% R (\d+)% C (\d+)% LFE (\d+)% Ls (\d+)% Rs (\d+)%', rep)
        if m:
            dev = max(abs(float(m.group(i + 1)) - sh[i]) for i in range(6))
            log(f"coded shares against the WAV's: at most {dev:.1f} points apart (the encoder prints whole percents)"
                + ('  <- CHECK: the MP3 Surround will not decode to this 5.1' if dev > 3.0 else ''))
        log(f"wrote {mp3} ({os.path.getsize(mp3) / 1e6:.1f} MB)")
        res['mp3'] = mp3
    log(f"done in {time.time() - t_all:.1f} s")
    return res


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# 8. mod_player.py hooks
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
def samples_from_mod(mod):
    """mod.samples (the build's GLSL sample table, before --declip touches it) -> list of dict(name x sr ls ll)."""
    out = []
    for s in list(getattr(mod, 'samples', []) or []):
        if not isinstance(s, dict):
            out.append(dict(name='', x=None, sr=8363.0, ls=0, ll=0))
            continue
        d = s.get('data')
        x = None
        if isinstance(d, (bytes, bytearray)):
            d = np.frombuffer(bytes(d), np.int8)
        if d is not None and len(d):
            a = np.asarray(d)
            x = a.astype(np.float64) / (32768.0 if a.dtype == np.int16 else 128.0) if a.dtype.kind in 'iu' \
                else a.astype(np.float64)
            if a.dtype == np.uint8:
                x = (a.astype(np.float64) - 128.0) / 128.0
        c5 = s.get('c2spd') or s.get('c5speed') or s.get('c5_speed') or 0
        if c5:
            sr = float(c5)
        elif '_xm_rel_note' in s:                              # XM: relative note + finetune in 1/128 semitone
            sr = 8363.0 * 2.0 ** ((int(s.get('_xm_rel_note') or 0) + int(s.get('finetune') or 0) / 128.0) / 12.0)
        else:                                                  # MOD: finetune nibble, 1/8 semitone
            sr = 8363.0 * 2.0 ** (_mod_finetune(s.get('finetune', 0)) / 96.0)
        out.append(dict(name=s.get('name') or '', x=x, sr=sr, ls=int(s.get('repeat_point') or 0),
                        ll=int(s.get('repeat_length') or 0) if int(s.get('repeat_length') or 0) > 2 else 0))
    return out


def _mod_finetune(ft):
    ft = int(ft or 0) & 0x0F
    return ft - 16 if ft > 7 else ft


def samples_from_it(modfile):
    import mikit_engine as me
    import nna_replay as nr
    pl = me.load_it_native(modfile)
    pcm = nr.load_pcm(modfile)
    out = []
    for i, s in enumerate(pl.samples):
        x = np.asarray(pcm[i][0], np.float64) if i < len(pcm) and pcm[i][0] is not None and len(pcm[i][0]) else None
        ls = int(getattr(s, 'loop_start', 0) or 0)
        le = int(getattr(s, 'loop_end', 0) or 0)
        out.append(dict(name=getattr(s, 'name', '') or '', x=x, sr=float(getattr(s, 'c5speed', 0) or 8363),
                        ls=ls, ll=(le - ls) if getattr(s, 'has_loop', False) and le > ls else 0))
    return out


def switches_from_args(args):
    g = lambda k, d: getattr(args, k, None) if getattr(args, k, None) is not None else d
    return dict(mix=str(g('s51_mix', DEFAULTS['mix'])), level=str(g('s51_level', DEFAULTS['level'])),
                hard=int(g('s51_hard', DEFAULTS['hard'])), lfe=str(g('s51_lfe', DEFAULTS['lfe'])),
                depth=str(g('s51_depth', DEFAULTS['depth'])), kit=str(g('s51_kit', DEFAULTS['kit'])),
                kbps=int(g('s51_kbps', DEFAULTS['kbps'])), lfloor=str(g('s51_lfloor', DEFAULTS['lfloor'])))


def stash(g, args, base, mod=None, fmt=None):
    """mod_player.py, --mp3s51: called where the build's base name is known (and before --declip edits the samples);
    on the IT NNA path, after build_nna. The render itself runs from run_request() at the end of the build."""
    if re.search(r'_part\d+$', os.path.basename(base)):      # one slice of an auto-split (--no-png) build: the
        g['_S51_REQ'] = None                                  # parent's full-song --png child makes the 5.1
        log(f"{os.path.basename(base)}: one part of a split build, no 5.1 of its own (the full-song build makes it)")
        return None
    req = dict(switches_from_args(args))
    req.update(modfile=os.path.abspath(args.modfile), base=os.path.basename(base),
               tabs=os.path.dirname(os.path.abspath(base)) or os.getcwd(), fmt=(fmt or '').lower())
    if mod is not None:
        req['samples'] = samples_from_mod(mod)
    g['_S51_REQ'] = req
    return req


def run_request(g):
    """mod_player.py's final `finally` (before --wav's render and the sweep): the 5.1 render of this build."""
    req = g.get('_S51_REQ')
    if not req:
        return None
    req = dict(req)
    try:
        import mixrate as _mr
        req['sr'] = int(_mr.SR())
    except Exception:
        req['sr'] = 44100
    if req['fmt'] == 'it':
        req['model_samples'] = samples_from_it(req['modfile'])        # mikit's sample order (the depth model's)
        if 'samples' not in req:                                       # the NNA engine indexes mikit's samples
            req['samples'] = req['model_samples']
            req['nna_csv'] = f"/tmp/{req['base']}_nna_tick.csv"
            req['nna_blob'] = f"/tmp/{req['base']}_nna.bin"
    wr = g.get('_WAV_REQ')
    req['out_dir'] = os.getcwd() if wr else req['tabs']
    if wr and len(wr) > 3 and wr[3]:                           # --wav-secs: the 5.1 gets the same length as --wav
        req['secs'] = float(wr[3])
    # the auto-split's full-song child is SONG-png_fullpng (its parent deletes SONG-png_fullpng_*): name it SONG
    req['name'] = re.sub(r'-(png|glsl)$', '', re.sub(r'_fullpng$', '', req['base']))
    req['se_path'] = os.path.join(os.path.dirname(os.path.abspath(g.get('__file__', __file__))), 'sound_exec.py')
    return build51(req)


# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
# 9. standalone: a finished build's kept tabs (--glsl, or an html build's before the sweep)
# ════════════════════════════════════════════════════════════════════════════════════════════════════════════
def main():
    import argparse
    ap = argparse.ArgumentParser(description='5.1 render + MP3 Surround of a mod2glsl build (its kept tabs).')
    ap.add_argument('module')
    ap.add_argument('--tabs', required=True, help='folder with BASE_shadertoy_common.glsl / _sound.glsl / BASE_player_data.png')
    ap.add_argument('--base', required=True, help='e.g. intro6-png')
    ap.add_argument('--out', required=True, help='folder for NAME_71.wav, NAME_51.wav and NAME_mp3s51.mp3')
    ap.add_argument('--name', default=None)
    ap.add_argument('--sr', type=int, default=0, help='the build rate (default: the tab\'s SAMP_PER_SEC / NNA_SR)')
    ap.add_argument('--mix', choices=('lanes', 'ring'), default=DEFAULTS['mix'],
                    help='lanes: Surrealizer\'s 8 lanes -> NAME_71.wav + the 5.1 fold; ring: the 5.1-ring mixer (no 7.1)')
    ap.add_argument('--level', choices=('stereo', 'unit'), default=DEFAULTS['level'],
                    help='stereo: each voice at its power in the stereo mix; unit: power 1 (constant power)')
    ap.add_argument('--hard', type=int, choices=(60, 90), default=DEFAULTS['hard'], help='the ring mixer only')
    ap.add_argument('--lfe', choices=('off', 'surrendo'), default=DEFAULTS['lfe'])
    ap.add_argument('--depth', choices=('on', 'off'), default=DEFAULTS['depth'])
    ap.add_argument('--kit', choices=('on', 'off'), default=DEFAULTS['kit'])
    ap.add_argument('--kbps', type=int, default=DEFAULTS['kbps'])
    ap.add_argument('--lfloor', choices=('on', 'off'), default=DEFAULTS['lfloor'])
    ap.add_argument('--secs', type=float, default=0.0)
    ap.add_argument('--threads', type=int, default=None)
    ap.add_argument('--no-encode', action='store_true')
    ap.add_argument('--keep', default=None, help='keep the patched tabs, executor and encoder side files here')
    ap.add_argument('--se', default=os.path.join(HERE, 'sound_exec.py') if os.path.exists(os.path.join(HERE, 'sound_exec.py'))
                    else '/Users/demos/Documents/MOD2GLSL/sound_exec.py', help='the sound_exec.py to patch (default: the one beside this file)')
    ap.add_argument('--engine', default=None, choices=(None, 'pattern', 'timeline', 'nna'))
    a = ap.parse_args()
    sys.path.insert(0, os.path.dirname(os.path.abspath(a.se)))
    from importlib import import_module
    fmt = os.path.splitext(a.module)[1].lower().lstrip('.')
    common = open(os.path.join(a.tabs, f'{a.base}_shadertoy_common.glsl')).read()
    sound = open(os.path.join(a.tabs, f'{a.base}_shadertoy_sound.glsl')).read()
    sr = a.sr
    if not sr:
        m = re.search(r'SAMP_PER_SEC = (\d+)', sound) or re.search(r'#define\s+NNA_SR\s+(\d+)', common + sound)
        sr = int(m.group(1)) if m else 44100
    req = dict(modfile=os.path.abspath(a.module), fmt=fmt, tabs=os.path.abspath(a.tabs), base=a.base,
               out_dir=os.path.abspath(a.out), name=a.name or re.sub(r'-(png|glsl)$', '', a.base), sr=sr,
               mix=a.mix, level=a.level,
               hard=a.hard, lfe=a.lfe, depth=a.depth, kit=a.kit, kbps=a.kbps, lfloor=a.lfloor, secs=a.secs, threads=a.threads,
               keep=a.keep, encode=not a.no_encode, se_path=os.path.abspath(a.se), engine=a.engine)
    if fmt == 'it':
        req['samples'] = samples_from_it(a.module)
        req['nna_csv'] = f"/tmp/{a.base}_nna_tick.csv"
        req['nna_blob'] = f"/tmp/{a.base}_nna.bin"
    else:
        argv0 = sys.argv
        sys.argv = ['mod_player.py']
        mp = import_module('mod_player')
        sys.argv = argv0
        if fmt == 's3m':
            mod = type('m', (), {'samples': mp.S3MFile(a.module).instruments})()
        elif fmt == 'xm':
            mod = type('m', (), {'samples': import_module('mod_player_archived').XMFile(a.module).samples})()
        else:
            mod = mp.MODFile(a.module)
        req['samples'] = samples_from_mod(mod)
    build51(req)


if __name__ == '__main__':
    main()
