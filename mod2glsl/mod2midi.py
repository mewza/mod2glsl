#!/usr/bin/env python3
"""mod2midi.py — export a tracker module (MOD / NST / S3M / XM / IT / MPTM) to a MIDI file
(SymMOD / MED / STM / MTM / M15 / WOW: `mod_player.py SONG --export-midi`, which converts them first).

Part of MOD2GLSL. Reuses the SAME mikit_engine playback the GLSL exporter uses:
the module is "played" into VoiceSegments (one contiguous note per voice trigger),
and each segment's pitch / velocity / timing becomes a MIDI note, grouped by
tracker channel into one MIDI track each.

    python mod2midi.py song.mod [out.mid]
    # or via the main tool:
    python mod_player.py song.mod --export-midi [out.mid]

What gets written beyond bare notes:
  * GM INSTRUMENTS — sample/instrument names are matched against a keyword table
    (IT prefers the instrument name, falling back to the sample name) and each
    note carries its GM program; program-change events are inserted whenever a
    channel switches instruments. Unrecognised names default to Grand Piano.
    NOTE: many classic MODs use sample names as song credits/greetings — those
    can't be identified and fall back to the default.
  * DRUMS — percussion-named samples (kick/snare/hat/crash/…) are routed to one
    "Drums" track on MIDI channel 10 with the proper GM percussion key (kick=36,
    snare=38, closed hat=42, …); toms/congas pick their key from the note pitch.
  * VOLUME ENVELOPES — each note's per-tick volume curve (tracker volume slides,
    tremolo, and IT/XM instrument volume envelopes — all already baked into the
    engine's tick_states) is written as CC11 Expression events; note velocity
    carries the note's peak level. Any standard MIDI player/DAW recognises this.

Still LOSSY by nature: per-tick PITCH effects (vibrato, portamento, arpeggio)
are flattened to the note-on pitch, and tempo changes stay time-accurate but may
not land on tidy bar lines (constant MIDI tempo, absolute-time placement).

Pitch is recovered correctly per sample: tick_states stores freq_hz = the sample
PLAYBACK rate, so the musical note is  60 + 12*log2(freq_hz / sample.c5speed)
(c5speed = the sample's Hz-at-C-5), which normalises every sample to its own C-5.
"""
import os
import re
import math
import struct

MIDDLE_C_MIDI = 60     # tracker C-5 (freq_hz == sample c5speed) maps to MIDI 60
TPQ           = 96     # MIDI ticks per quarter note
CC_EXPRESSION = 11
CC_THRESHOLD  = 3      # min CC11 delta worth an event (keeps envelope streams lean)

# ──────────────────────────────────────────────────────────────────────────────
# Instrument-name → GM classification
# ──────────────────────────────────────────────────────────────────────────────
# First match wins, drums checked before melodic. Short tokens (≤2 chars, e.g.
# "bd", "sd", "hh", "bs") only match on word boundaries so "bd" doesn't fire
# inside ordinary words. Same brass/bass guard as mod_player._is_bass_sample.

def _tom_key(note):    return 45 if note < 52 else (47 if note < 60 else 50)
def _conga_key(note):  return 64 if note < 60 else 63
def _generic_key(note): return max(35, min(81, note))   # any GM kit key is valid

# (keywords, GM percussion key | callable(note)->key, label)
DRUM_MAP = [
    (('bassdrum', 'bass drum', 'bassdr', 'bdrum', 'kickdrum', 'kick', 'bd'), 36, 'Bass Drum'),
    (('snaredrum', 'snare', 'snr', 'sd'),                    38, 'Acoustic Snare'),
    (('sidestick', 'side stick', 'rimshot', 'rim'),          37, 'Side Stick'),
    (('handclap', 'clap'),                                   39, 'Hand Clap'),
    (('open hat', 'openhat', 'open hihat', 'open hi-hat', 'open hi hat',
      'hihat open', 'hi-hat open', 'hat open', 'open hh', 'hh open', 'ohh',
      'ohihat', 'ohat', 'hatop'),                            46, 'Open Hi-Hat'),
    (('pedal hat', 'pedalhat', 'phh'),                       44, 'Pedal Hi-Hat'),
    (('hihat', 'hi-hat', 'hi hat', 'closedhat', 'closed hat', 'chh', 'hh', 'hat'), 42, 'Closed Hi-Hat'),
    (('crash',),                                             49, 'Crash Cymbal'),
    (('ride bell', 'ridebell'),                              53, 'Ride Bell'),
    (('ride',),                                              51, 'Ride Cymbal'),
    (('china',),                                             52, 'Chinese Cymbal'),
    (('splash',),                                            55, 'Splash Cymbal'),
    (('cymbal', 'cymb', 'cym'),                              49, 'Crash Cymbal'),
    (('tom',),                                               _tom_key, 'Tom (pitch-picked)'),
    (('cowbell', 'cowbel', 'cbell'),                         56, 'Cowbell'),
    (('tambourine', 'tambourin', 'tamb'),                    54, 'Tambourine'),
    (('shaker', 'maracas', 'maraca'),                        70, 'Maracas'),
    (('cabasa',),                                            69, 'Cabasa'),
    (('conga',),                                             _conga_key, 'Conga (pitch-picked)'),
    (('bongo',),                                             60, 'Hi Bongo'),
    (('timbale',),                                           65, 'High Timbale'),
    (('agogo',),                                             67, 'Agogo'),
    (('claves', 'clave'),                                    75, 'Claves'),
    (('woodblock', 'wood block', 'wblock'),                  76, 'Wood Block'),
    (('triangle',),                                          81, 'Open Triangle'),
    (('guiro',),                                             73, 'Guiro'),
    (('cuica',),                                             78, 'Cuica'),
    (('vibraslap',),                                         58, 'Vibraslap'),
    (('percussion', 'perc', 'drum'),                         _generic_key, 'Percussion (pitch-picked)'),
]

# (keywords, GM program 0-based, label) — ordered most-specific → generic.
PROG_MAP = [
    (('steel drum', 'steeldrum'),                            114, 'Steel Drums'),
    (('boesendorfer', 'bosendorfer', 'steinway', 'grand piano', 'grandpiano'), 0, 'Acoustic Grand Piano'),
    (('honky',),                                             3,  'Honky-tonk Piano'),
    (('epiano', 'e-piano', 'e piano', 'elpiano', 'elec piano', 'electric piano', 'rhodes', 'wurli', 'dxpiano'), 4, 'Electric Piano 1'),
    (('piano', 'pno', 'klavier'),                            0,  'Acoustic Grand Piano'),
    (('harpsichord', 'harpsi', 'cembalo'),                   6,  'Harpsichord'),
    (('clavinet', 'clavi'),                                  7,  'Clavinet'),
    (('celesta', 'celeste'),                                 8,  'Celesta'),
    (('glockenspiel', 'glocken', 'glock'),                   9,  'Glockenspiel'),
    (('music box', 'musicbox', 'musbox'),                    10, 'Music Box'),
    (('vibraphone', 'vibes', 'vibe'),                        11, 'Vibraphone'),
    (('marimba',),                                           12, 'Marimba'),
    (('xylophone', 'xylo'),                                  13, 'Xylophone'),
    (('tubular', 'church bell', 'churchbell'),               14, 'Tubular Bells'),
    (('kalimba',),                                           108, 'Kalimba'),
    (('dulcimer',),                                          15, 'Dulcimer'),
    (('hammond', 'drawbar', 'b3'),                           16, 'Drawbar Organ'),
    (('church organ', 'churchorg', 'pipe organ', 'pipeorgan'), 19, 'Church Organ'),
    (('rock organ', 'rockorgan'),                            18, 'Rock Organ'),
    (('organ', 'orgel'),                                     16, 'Drawbar Organ'),
    (('accordion', 'akkordeon'),                             21, 'Accordion'),
    (('harmonica',),                                         22, 'Harmonica'),
    (('nylon', 'classical gui', 'spanish'),                  24, 'Nylon Guitar'),
    (('distortion', 'distgtr', 'dist gui', 'distguit', 'fuzz'), 30, 'Distortion Guitar'),
    (('overdrive', 'odgtr'),                                 29, 'Overdriven Guitar'),
    (('muted gui', 'mutegtr', 'muted gtr'),                  28, 'Muted Guitar'),
    (('jazz gui', 'jazzgtr'),                                26, 'Jazz Guitar'),
    (('eguitar', 'e-guitar', 'elec gui', 'electric gui', 'egtr', 'clean gui', 'cleangtr'), 27, 'Clean Electric Guitar'),
    (('guitar', 'gitarr', 'gtr', 'guit'),                    25, 'Steel Guitar'),
    (('sitar',),                                             104, 'Sitar'),
    (('banjo',),                                             105, 'Banjo'),
    (('shamisen', 'shami'),                                  106, 'Shamisen'),
    (('koto',),                                              107, 'Koto'),
    (('bagpipe',),                                           109, 'Bagpipe'),
    (('bassoon', 'fagott'),                                  70, 'Bassoon'),
    (('synbrass', 'synth brass', 'synthbrass'),              62, 'Synth Brass 1'),
    (('brass',),                                             61, 'Brass Section'),
    (('contrabass', 'double bass', 'doublebass', 'upright', 'acoustic bass', 'ac.bass'), 32, 'Acoustic Bass'),
    (('fretless',),                                          35, 'Fretless Bass'),
    (('slap bass', 'slapbass', 'slap'),                      36, 'Slap Bass 1'),
    (('synbass', 'synth bass', 'synthbass', 'sub bass', 'subbass', 'sub', '303', 'acid'), 38, 'Synth Bass 1'),
    (('pick bass', 'pickbass'),                              34, 'Picked Bass'),
    (('bass', 'bs'),                                         33, 'Fingered Bass'),
    (('pizzicato', 'pizz'),                                  45, 'Pizzicato Strings'),
    (('violin',),                                            40, 'Violin'),
    (('viola',),                                             41, 'Viola'),
    (('cello', 'violoncell'),                                42, 'Cello'),
    (('fiddle',),                                            110, 'Fiddle'),
    (('harp',),                                              46, 'Orchestral Harp'),
    (('timpani', 'timp', 'pauke'),                           47, 'Timpani'),
    (('synstr', 'synth str', 'synthstr'),                    50, 'Synth Strings 1'),
    (('tremolo',),                                           44, 'Tremolo Strings'),
    (('strings', 'string', 'streich'),                       48, 'String Ensemble 1'),
    (('choir', 'chorus', 'aah', 'ahh', 'vocal'),             52, 'Choir Aahs'),
    (('ooh', 'voice', 'vox', 'voix'),                        53, 'Voice Oohs'),
    (('orchestra hit', 'orchhit', 'orch hit'),               55, 'Orchestra Hit'),
    (('trumpet', 'trompet', 'tpt'),                          56, 'Trumpet'),
    (('trombone', 'tbone', 'posaune'),                       57, 'Trombone'),
    (('tuba',),                                              58, 'Tuba'),
    (('french horn', 'frenchhorn', 'frhorn', 'waldhorn', 'horn'), 60, 'French Horn'),
    (('soprano sax', 'sopranosax'),                          64, 'Soprano Sax'),
    (('tenor sax', 'tenorsax'),                              66, 'Tenor Sax'),
    (('baritone sax', 'bari sax', 'barisax'),                67, 'Baritone Sax'),
    (('sax', 'saxophon'),                                    65, 'Alto Sax'),
    (('oboe',),                                              68, 'Oboe'),
    (('english horn',),                                      69, 'English Horn'),
    (('clarinet', 'klarinet'),                               71, 'Clarinet'),
    (('piccolo',),                                           72, 'Piccolo'),
    (('pan flute', 'panflute', 'panpipe'),                   75, 'Pan Flute'),
    (('flute', 'floete', 'flt'),                             73, 'Flute'),
    (('recorder', 'blockfl'),                                74, 'Recorder'),
    (('shakuhachi', 'shaku'),                                77, 'Shakuhachi'),
    (('whistle',),                                           78, 'Whistle'),
    (('ocarina',),                                           79, 'Ocarina'),
    (('bottle',),                                            76, 'Blown Bottle'),
    (('square', 'sqr', 'pulse', 'chip'),                     80, 'Square Lead'),
    (('sawtooth', 'saw'),                                    81, 'Saw Lead'),
    (('calliope',),                                          82, 'Calliope Lead'),
    (('charang',),                                           84, 'Charang Lead'),
    (('lead', 'ld'),                                         81, 'Saw Lead'),
    (('sweep',),                                             95, 'Sweep Pad'),
    (('warm pad', 'warmpad'),                                89, 'Warm Pad'),
    (('polysynth', 'poly'),                                  90, 'Polysynth'),
    (('pad',),                                               89, 'Warm Pad'),
    (('bell',),                                              14, 'Tubular Bells'),
    (('atmosphere', 'atmos'),                                99, 'FX Atmosphere'),
    (('crystal',),                                           98, 'FX Crystal'),
    (('goblin',),                                            101, 'FX Goblins'),
    (('sci-fi', 'scifi'),                                    103, 'FX Sci-Fi'),
    (('seashore', 'ocean'),                                  122, 'Seashore'),
    (('helicopter',),                                        125, 'Helicopter'),
    (('applause',),                                          126, 'Applause'),
    (('gunshot',),                                           127, 'Gunshot'),
    (('synth', 'syn'),                                       81, 'Saw Lead'),
]

DEFAULT_PROG, DEFAULT_LABEL = 0, 'Acoustic Grand Piano (default)'


def _has_kw(name, kw):
    """Substring match; tokens ≤2 chars require word boundaries ("bd1" ok,
    "abdomen" not)."""
    if len(kw) <= 2:
        return re.search(r'(?<![a-z0-9])' + re.escape(kw) + r'(?![a-z0-9])', name) is not None
    return kw in name


def classify_name(name):
    """('drum', key|callable, label) or ('prog', program, label). Unknown /
    empty names → default melodic program."""
    n = (name or '').lower().strip()
    if not n:
        return ('prog', DEFAULT_PROG, DEFAULT_LABEL)
    # melodic overrides that would otherwise trip the drum table
    if 'steel' in n and 'drum' in n:
        return ('prog', 114, 'Steel Drums')
    for kws, key, label in DRUM_MAP:
        for kw in kws:
            if _has_kw(n, kw):
                return ('drum', key, label)
    for kws, prog, label in PROG_MAP:
        for kw in kws:
            # the mod_player._is_bass_sample guard: "bass" inside "brass" only
            if kw == 'bass' and 'brass' in n and 'bass' not in n.replace('brass', ''):
                continue
            if _has_kw(n, kw):
                return ('prog', prog, label)
    return ('prog', DEFAULT_PROG, DEFAULT_LABEL)


# ──────────────────────────────────────────────────────────────────────────────
# Module loading (mikit_engine; archived engine for XM)
# ──────────────────────────────────────────────────────────────────────────────

def _freq_to_midi(freq_hz, c5speed, root_midi=None):
    """Musical MIDI note for a sample playing at freq_hz Hz. freq_hz/c5speed is
    the playback-rate ratio; the SOUNDING pitch is the sample's own recorded
    root shifted by that ratio. root_midi = the recording's pitch at C-5
    playback (detected from the PCM); None → assume the recording is a C-4
    (the old rate-relative behavior)."""
    if freq_hz <= 0.0 or c5speed <= 0:
        return -1
    base = float(MIDDLE_C_MIDI) if root_midi is None else float(root_midi)
    return int(round(base + 12.0 * math.log2(freq_hz / float(c5speed))))


def _detect_root_midi(pcm, sr, with_chord=False):
    """Root pitch (float MIDI) of a sample recording played at `sr` Hz, or None
    if undetectable (silence / noise / too short). FFT + harmonic-product
    estimate with an octave-error guard and a tonality gate (drums → None)."""
    try:
        import numpy as np
    except Exception:
        return (None, None) if with_chord else None
    if pcm is None or sr <= 0 or len(pcm) < int(0.25 * sr):
        return (None, None) if with_chord else None
    x = np.asarray(pcm, dtype=np.float64)[:int(min(len(pcm), 1.2 * sr))]
    x = x - x.mean()
    if np.abs(x).max() < 1e-4:
        return (None, None) if with_chord else None
    w = x * np.hanning(len(x))
    NF = 1 << max(14, int(math.ceil(math.log2(len(w)))))
    S = np.abs(np.fft.rfft(w, NF))
    F = np.fft.rfftfreq(NF, 1.0 / sr)
    lo = np.searchsorted(F, 25.0)
    hi = np.searchsorted(F, min(2000.0, sr * 0.45))
    if hi <= lo + 8:
        return (None, None) if with_chord else None
    # harmonic-series scoring over a semitone grid — HPS products lock onto
    # subharmonics/fifths on real piano samples (found: octave-low, fifth-low,
    # third-low roots on boesendorfer.mod slots 1/7/8). Additive 1/k-weighted
    # harmonic sums are far more robust.
    def pk(fc):
        a = np.searchsorted(F, fc * 0.98); b = np.searchsorted(F, fc * 1.02)
        return float(S[a:b].max()) if b > a else 0.0
    def hscore(f):
        if f < 27.0 or f > sr * 0.45:
            return 0.0
        s = 0.0
        for h in range(1, 9):
            fh = h * f
            if fh >= sr * 0.48:
                break
            s += pk(fh) / h
        return s
    grid = 27.5 * 2.0 ** (np.arange(0, 6.01, 0.25 / 12.0))   # A0..A6, 1/4-semitone
    grid = grid[grid < min(2000.0, sr * 0.45)]
    scores = np.array([hscore(g) for g in grid])
    smax = float(scores.max())
    if smax < 6.0 * float(np.median(S[lo:hi])):
        return ((None, None) if with_chord else None)  # no tonal structure → noise/percussion
    # subharmonics/spurious combos collect the same peaks at lower weights and
    # score close to the true f0 — among near-ties, the HIGHEST candidate wins
    bi = int(np.max(np.where(scores >= 0.92 * smax)))
    # CHORD samples (a sampled triad) have no single f0 and the scorer lands on
    # an upper chord tone. If a comparably-prominent component sits a minor
    # third, major third, or fifth BELOW the winner, the winner is the 3rd/5th
    # of a triad — the perceived root is that lower component. (boesendorfer
    # slots 7/8 are sampled C-major / C-minor triads rooted at C3.)
    chord = None
    for down in (3, 4, 7):
        gj = bi - down * 4                      # grid is 1/4-semitone steps
        if gj < 0:
            continue
        if pk(grid[gj]) >= 0.65 * pk(grid[bi]) and scores[gj] >= 0.75 * smax:
            bi = gj
            chord = 'min' if down == 3 else 'maj' if down == 4 else None
            if down == 7:                       # winner was the fifth — find the third
                p3 = pk(grid[gj+12]) if gj+12 < len(grid) else 0.0
                p4 = pk(grid[gj+16]) if gj+16 < len(grid) else 0.0
                ref = pk(grid[gj])
                if   p4 >= 0.4*ref and p4 >= p3: chord = 'maj'
                elif p3 >= 0.4*ref:              chord = 'min'
            break
    if 0 < bi < len(grid) - 1:            # parabolic refine in log-frequency
        al, be, ga = scores[bi-1], scores[bi], scores[bi+1]
        p = 0.5 * (al - ga) / (al - 2*be + ga + 1e-12)
        p = min(max(p, -0.5), 0.5)
    else:
        p = 0.0
    f0 = float(grid[bi] * 2.0 ** (p * (0.25 / 12.0)))
    note = 69.0 + 12.0 * math.log2(f0 / 440.0)
    return (note, chord) if with_chord else note


def _sample_pcm_list(modfile, fmt):
    """Index-aligned float32 PCM per sample slot (render_pcm decoders; S3M via
    the archived S3MFile). [] on any failure → rate-relative pitch fallback."""
    try:
        if fmt == 'mod':
            import render_pcm as rp; return rp.decode_mod_pcm(modfile)
        if fmt == 'it':
            import render_pcm as rp; return rp.decode_it_pcm(modfile)
        if fmt == 'xm':
            import render_pcm as rp; return rp.decode_xm_pcm(modfile)
        if fmt == 's3m':
            import numpy as np
            import mod_player_archived as mpa
            out = []
            for s in mpa.S3MFile(modfile).samples:
                d = s.get('data') if isinstance(s, dict) else None
                out.append(np.asarray(d, dtype=np.float32) / 128.0
                           if d is not None and len(d) else None)
            return out
    except Exception as e:
        print(f"   ⚠ PCM decode for root-pitch failed ({e}); "
              f"falling back to rate-relative pitch")
    return []


def _load_player(modfile, fmt=None):
    """Load MOD/NST/S3M/IT/MPTM via mikit_engine (XM via the archived engine) → a run-able
    player whose .run() yields VoiceSegments."""
    import mikit_engine as me
    fmt = (fmt or modfile.rsplit('.', 1)[-1]).lower()
    loader = getattr(me, {'it':  'load_it_native',
                          'mptm': 'load_it_native',     # OpenMPT's IT (v2.1)
                          's3m': 'load_s3m_native',
                          'mod': 'load_mod_native',
                          'nst': 'load_mod_native'}.get(fmt, ''), None)   # NoiseTracker: a 4-channel MOD (v2.1)
    if loader is None:
        # XM (mikit_engine has no native XM loader) → validated archived engine,
        # which yields the SAME VoiceSegment shape (+ _tick_tempos).
        try:
            import mod_player_archived as mpa
            loader = getattr(mpa, {'xm': 'load_xm_native'}.get(fmt, ''), None)
        except Exception:
            loader = None
    if loader is None:
        raise ValueError(f"MIDI export: no loader for '.{fmt}' modules "
                         f"(supported: mod, nst, s3m, xm, it, mptm; SymMOD / MED / STM / MTM / M15 / WOW: "
                         f"mod_player.py SONG --export-midi converts them first)")
    return loader(modfile)


def _tick_to_seconds(player):
    """Return  abs_tick -> wall-clock seconds.  Uses the per-tick tempo log when
    present (honours Txx tempo changes); else the constant initial tempo. A
    tracker tick lasts 2.5 / BPM seconds."""
    tempos = getattr(player, '_tick_tempos', None)
    if tempos:
        tbl = [0.0] * (len(tempos) + 1)
        acc = 0.0
        for i, bpm in enumerate(tempos):
            tbl[i] = acc
            acc += 2.5 / max(int(bpm), 1)
        tbl[-1] = acc
        n = len(tbl)
        return lambda tk: tbl[tk if 0 <= tk < n else (0 if tk < 0 else n - 1)]
    bpm = max(int(getattr(player, 'initial_tempo', 125)), 1)
    step = 2.5 / bpm
    return lambda tk: max(0, tk) * step


def _segment_names(seg, samples, instruments):
    """(instrument_name, sample_name) for a segment — either may be ''. The
    archived XM engine's VoiceSegment has no instr_idx, hence the getattr."""
    inst_nm = ''
    ii = getattr(seg, 'instr_idx', -1)
    if ii is not None and 0 <= ii < len(instruments):
        inst_nm = (getattr(instruments[ii], 'name', '') or '').strip()
    smp_nm = ''
    si = seg.sample_idx
    if 0 <= si < len(samples):
        smp_nm = (getattr(samples[si], 'name', '') or '').strip()
    return inst_nm, smp_nm


def _specificity(cls):
    """How much a classification actually tells us: specific drum > pitch-picked
    drum family (tom/conga) > generic percussion > recognised melodic > default."""
    kind, val, label = cls
    if kind == 'drum':
        if not callable(val):
            return 4
        return 2 if val is _generic_key else 3
    return 0 if label == DEFAULT_LABEL else 1


def _classify_segment(inst_nm, smp_nm, classify):
    """Classify by instrument name AND sample name, keep the more specific one
    (ties → instrument name). Handles IT DrumKit instruments, where the
    instrument is a generic 'DrumKit' but each pitch's SAMPLE is the specific
    kick/snare/hat."""
    ci, cs = classify(inst_nm), classify(smp_nm)
    name, cls = (inst_nm, ci) if _specificity(ci) >= _specificity(cs) else (smp_nm, cs)
    if not name:
        name = inst_nm or smp_nm
    return name, cls


# ──────────────────────────────────────────────────────────────────────────────
# Export
# ──────────────────────────────────────────────────────────────────────────────

def export_midi(modfile, out_path=None, fmt=None, quiet=False, pedal=True):
    """Convert a tracker module to a Standard MIDI File. Returns the output path."""
    fmt         = (fmt or modfile.rsplit('.', 1)[-1]).lower()
    player      = _load_player(modfile, fmt)
    segments    = player.run()
    t2s         = _tick_to_seconds(player)
    samples     = getattr(player, 'samples', []) or []
    instruments = getattr(player, 'instruments', []) or []

    # per-sample recorded root pitch → sounding-pitch export. Without this,
    # multisampled instruments (e.g. a piano sampled per octave) all collapse
    # toward C-4 because only the playback-rate ratio is exported.
    _pcms = _sample_pcm_list(modfile, fmt)
    roots, chords = [], []
    for _i, _s in enumerate(samples):
        _pcm = _pcms[_i] if _i < len(_pcms) else None
        _r, _c = _detect_root_midi(_pcm, float(getattr(_s, 'c5speed', 8363) or 8363),
                                   with_chord=True)
        roots.append(_r); chords.append(_c)
    n_rooted = sum(1 for r in roots if r is not None)
    bpm         = max(int(getattr(player, 'initial_tempo', 125)), 1)
    tempo_us    = int(round(60_000_000 / bpm))       # MIDI tempo = module BPM
    sec2tick    = lambda s: int(round(s * TPQ * bpm / 60.0))

    # classify every sample/instrument once (report + per-note lookup)
    cls_cache = {}   # name -> (kind, key/prog, label)

    def classify(name):
        if name not in cls_cache:
            cls_cache[name] = classify_name(name)
        return cls_cache[name]

    # notes: melodic per tracker channel, drums pooled
    melodic = {}     # channel -> [(start, dur, note, peak_vol_f, prog, ccs)]
    drums   = []     # [(start, dur, key, peak_vol_f)]
    used    = {}     # (name, kind, val, label) -> note count   (for the report)
    n_chord = {}     # slot -> triggers expanded to triads
    n_skip  = 0
    max_vol = 0.0

    for seg in segments:
        ts = seg.tick_states
        if not ts:
            continue
        freq_hz, vol0 = ts[0][1], ts[0][2]
        c5, root = 8363, None
        si = seg.sample_idx                          # 0-based (−1 = no sample)
        if 0 <= si < len(samples):
            c5 = getattr(samples[si], 'c5speed', 8363) or 8363
            root = roots[si] if si < len(roots) else None
        note = _freq_to_midi(freq_hz, c5, root)
        peak = max(st[2] for st in ts)               # loudest tick = velocity
        if note < 0 or note > 127 or peak <= 0.0009:
            n_skip += 1
            continue
        end_tick = seg.end_tick if seg.end_tick >= 0 else (ts[-1][0] + 1)
        st = sec2tick(t2s(seg.start_tick))
        en = sec2tick(t2s(end_tick))
        dur = max(1, en - st)
        if peak > max_vol:
            max_vol = peak

        inst_nm, smp_nm = _segment_names(seg, samples, instruments)
        name, (kind, val, label) = _classify_segment(inst_nm, smp_nm, classify)
        if kind == 'drum':
            key = val(note) if callable(val) else val
            drums.append((st, dur, key, peak))
            used[(name, 'drum', key if not callable(val) else -1, label)] = \
                used.get((name, 'drum', key if not callable(val) else -1, label), 0) + 1
        else:
            # volume envelope → CC11 stream (relative to the note's peak level)
            ccs = []
            last_cc = None
            for row in ts:
                cc = min(127, int(round(127.0 * row[2] / peak)))
                if last_cc is None or abs(cc - last_cc) >= CC_THRESHOLD:
                    tk = sec2tick(t2s(row[0]))
                    if tk >= st + dur:
                        break
                    ccs.append((tk, cc))
                    last_cc = cc
            if len(ccs) == 1 and ccs[0][1] >= 127 - CC_THRESHOLD:
                ccs = []                              # flat note — no envelope
            melodic.setdefault(seg.channel, []).append(
                (st, dur, note, peak, val, ccs))
            # CHORD SAMPLES (a sampled triad in one slot): the tracker sounds
            # root+3rd+5th from a single trigger — export all three voices
            _cq = chords[si] if 0 <= si < len(chords) else None
            if _cq:
                for iv in ((4, 7) if _cq == 'maj' else (3, 7)):
                    if note + iv <= 127:
                        melodic[seg.channel].append((st, dur, note + iv, peak, val, ccs))
                n_chord[si] = n_chord.get(si, 0) + 1
            used[(name, 'prog', val, label)] = used.get((name, 'prog', val, label), 0) + 1

    # velocity normalisation: loudest note in the file → 127
    vscale = (127.0 / max_vol) if max_vol > 0.0 else 127.0
    vel_of = lambda v: max(1, min(127, int(round(v * vscale))))

    # ── build MIDI tracks: melodic channels ascending (NNA ghosts last), then Drums
    chans = sorted(melodic, key=lambda c: (c < 0, c))
    ch_pool = [c for c in range(16) if c != 9]        # 15 melodic MIDI channels
    tracks = []                                       # (name, [(tick, pri, bytes)])
    n_cc = n_prog = 0

    # ── auto-pedal (bass-anchor legato pedaling) ──────────────────────────────
    # Trackers have NO pedal: a note simply rings until its channel is reused,
    # and the "held pedal" feel of piano modules lives in the music's structure.
    # Reconstruct it the way a pianist pedals: press at the start, LIFT exactly
    # when a new bass note (harmony change) sounds, CATCH ~60ms later. Emitted
    # as CC64 on piano-family channels; disable with --no-pedal.
    ped_anchors, ped_catch = [], 0
    if pedal:
        spt_ = tempo_us / 1e6 / TPQ
        grace   = max(1, int(round(0.25 / spt_)))     # merge anchors < 250ms apart
        maxhold = max(1, int(round(1.60 / spt_)))     # pedal hygiene: never hold longer
        ped_catch = max(1, int(round(0.06 / spt_)))   # lift→catch gap
        # anchors: every new BASS note (harmony change), plus ANY onset once the
        # pedal has been down > maxhold — treble-only passages must re-pedal too,
        # or notes blur on until the next bass note (heard as "won't stop")
        onsets = sorted((st, note < 55) for chn in melodic
                        for (st, dur, note, peak, prog, ccs) in melodic[chn])
        last = None
        for st, is_bass in onsets:
            if last is None or (is_bass and st - last > grace) or st - last > maxhold:
                ped_anchors.append(st); last = st
    n_ped = 0

    for i, ch in enumerate(chans):
        mch = ch_pool[i % len(ch_pool)]
        ev = []
        notes = sorted(melodic[ch], key=lambda nt: nt[0])
        cur_prog = None
        last_cc = 127
        prog_count = {}
        for st, dur, note, peak, prog, ccs in notes:
            if prog != cur_prog:
                ev.append((st, 1, bytes([0xC0 | mch, prog])))
                cur_prog = prog
                n_prog += 1
            prog_count[prog] = prog_count.get(prog, 0) + 1
            if ccs:
                for tk, cc in ccs:
                    ev.append((tk, 1, bytes([0xB0 | mch, CC_EXPRESSION, cc])))
                    last_cc = cc
                    n_cc += 1
            elif last_cc != 127:                      # flat note after an envelope
                ev.append((st, 1, bytes([0xB0 | mch, CC_EXPRESSION, 127])))
                last_cc = 127
                n_cc += 1
            ev.append((st,        2, bytes([0x90 | mch, note & 0x7f, vel_of(peak)])))
            ev.append((st + dur,  0, bytes([0x80 | mch, note & 0x7f, 0])))
        # track name = channel + its dominant instrument
        top = max(prog_count, key=prog_count.get) if prog_count else DEFAULT_PROG
        if ped_anchors and top < 8 and notes:         # piano-family → sustain pedal
            first = min(notes[0][0], ped_anchors[0])
            last = max(st + dur for st, dur, _n, _p, _pr, _c in notes)
            ev.append((first, 1, bytes([0xB0 | mch, 64, 127])))
            n_ped += 1
            for a in ped_anchors:
                if a <= first or a >= last:
                    continue
                ev.append((a,             1, bytes([0xB0 | mch, 64, 0])))
                ev.append((a + ped_catch, 1, bytes([0xB0 | mch, 64, 127])))
                n_ped += 2
            ev.append((last, 1, bytes([0xB0 | mch, 64, 0])))
            n_ped += 1
        top_label = next((l for _k, p, l in PROG_MAP if p == top), DEFAULT_LABEL) \
            if prog_count else DEFAULT_LABEL
        tname = (f"Channel {ch + 1}: {top_label}" if ch >= 0
                 else f"NNA ghosts: {top_label}")
        tracks.append((tname, ev))

    if drums:
        ev = [(0, 1, bytes([0xC0 | 9, 0]))]           # Standard Kit
        for st, dur, key, peak in sorted(drums, key=lambda d: d[0]):
            ev.append((st,       2, bytes([0x90 | 9, key & 0x7f, vel_of(peak)])))
            ev.append((st + dur, 0, bytes([0x80 | 9, key & 0x7f, 0])))
        tracks.append(("Drums", ev))

    if not tracks:
        tracks = [("(empty)", [])]

    if out_path is None:
        out_path = os.path.splitext(modfile)[0] + '.mid'
    _write_midi(out_path, tracks, tpq=TPQ, tempo=tempo_us)

    if not quiet:
        n_mel = sum(len(v) for v in melodic.values())
        extra = f"  ({n_skip} skipped)" if n_skip else ""
        print(f"   🎹  MIDI export: {n_mel} notes + {len(drums)} drum hits / "
              f"{len(tracks)} tracks @ {bpm} BPM → {out_path}{extra}")
        for _si, _cnt in sorted(n_chord.items()):
            print(f"       slot {_si+1} = sampled {chords[_si].upper()} TRIAD -> "
                  f"expanded to 3 notes ({_cnt} triggers)")
        if samples:
            print(f"       sounding-pitch export: root detected for {n_rooted}/"
                  f"{sum(1 for s in samples if getattr(s, 'length', 0) > 0)} samples"
                  + ("" if n_rooted else "  (rate-relative fallback)"))
        if n_cc or n_prog:
            print(f"       {n_prog} program changes, {n_cc} CC11 volume-envelope events")
        if n_ped:
            print(f"       {n_ped} CC64 sustain-pedal events (bass-anchor auto-pedal, "
                  f"{len(ped_anchors)} harmony anchors)")
        print(f"   🎼  instrument map (by sample/instrument name):")
        for (name, kind, val, label), cnt in sorted(used.items(),
                                                    key=lambda kv: -kv[1]):
            shown = name if name else '(unnamed)'
            what = (f"Drums: {label}" if kind == 'drum'
                    else f"{label} (prog {val})")
            print(f"       {shown[:30]:32s} → {what:38s} ×{cnt}")
    return out_path


# ──────────────────────────────────────────────────────────────────────────────
# Standard MIDI File writer
# ──────────────────────────────────────────────────────────────────────────────

def _write_midi(path, tracks, tpq=96, tempo=500000):
    """Type-1 SMF. `tracks` = [(name, events)] with events = [(tick, pri, msg)];
    pri sorts note-off(0) < CC/program(1) < note-on(2) at equal ticks. Track 0
    carries the tempo."""
    def vlq(n):
        out = bytearray([n & 0x7f]); n >>= 7
        while n:
            out.insert(0, (n & 0x7f) | 0x80); n >>= 7
        return bytes(out)
    chunks = b""
    for ti, (name, events) in enumerate(tracks):
        ev = list(events)
        if name:
            nm = name.encode('ascii', 'replace')[:127]
            ev.append((0, 0, b"\xff\x03" + vlq(len(nm)) + nm))
        if ti == 0:
            ev.append((0, 0, b"\xff\x51\x03" + struct.pack(">I", tempo)[1:]))
        ev.sort(key=lambda e: (e[0], e[1]))
        data, last = b"", 0
        for tick, _pri, msg in ev:
            data += vlq(tick - last) + msg; last = tick
        data += vlq(0) + b"\xff\x2f\x00"
        chunks += b"MTrk" + struct.pack(">I", len(data)) + data
    hdr = b"MThd" + struct.pack(">IHHH", 6, 1, len(tracks), tpq)
    with open(path, "wb") as f:
        f.write(hdr + chunks)


if __name__ == "__main__":
    import sys
    args = [a for a in sys.argv[1:] if a != "--no-pedal"]
    pedal = "--no-pedal" not in sys.argv
    if not args:
        print("usage: python mod2midi.py <module.(mod|nst|s3m|xm|it|mptm)> [out.mid] [--no-pedal]")
        sys.exit(1)
    export_midi(args[0], args[1] if len(args) > 1 else None, pedal=pedal)
