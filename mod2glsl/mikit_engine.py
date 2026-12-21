"""mikit_engine.py — Python port of MikIT's IT/XM/S3M tick engine.

Simulates playback tick-by-tick (exactly like MikIT / ImpulseTracker) and
produces a compact timeline of voice segments.  mod_player.py feeds this
timeline into the GLSL Sound shader instead of trying to re-simulate effects
inside stateless GLSL.

Output: list[VoiceSegment] — one entry per contiguous note-on event on any
virtual voice.  The GLSL reads segments, looks up which one covers the current
time T, and does straightforward sample playback with the pre-baked state.
"""

import struct
import math
from dataclasses import dataclass, field
from typing import Optional, List

# ──────────────────────────────────────────────────────────────────────────────
# MikIT lookup tables  (from mmod_it1.cpp — verbatim)
# ──────────────────────────────────────────────────────────────────────────────

PITCH_TABLE = [
    2048,   2170,   2299,   2435,   2580,   2734,
    2896,   3069,   3251,   3444,   3649,   3866,
    4096,   4340,   4598,   4871,   5161,   5468,
    5793,   6137,   6502,   6889,   7298,   7732,
    8192,   8679,   9195,   9742,  10321,  10935,
    11585,  12274,  13004,  13777,  14596,  15464,
    16384,  17358,  18390,  19484,  20643,  21870,
    23170,  24548,  26008,  27554,  29193,  30929,
    32768,  34716,  36781,  38968,  41285,  43740,
    46341,  49097,  52016,  55109,  58386,  61858,
    65536,  69433,  73562,  77936,  82570,  87480,
    92682,  98193, 104032, 110218, 116772, 123715,
   131072, 138866, 147123, 155872, 165140, 174960,
   185364, 196386, 208064, 220436, 233544, 247431,
   262144, 277732, 294247, 311744, 330281, 349920,
   370728, 392772, 416128, 440872, 467088, 494862,
   524288, 555464, 588493, 623487, 660561, 699841,
   741455, 785544, 832255, 881744, 934175, 989724,
  1048576,1110928,1176987,1246974,1321123,1399681,
  1482910,1571089,1664511,1763488,1868350,1979448,
]

FINE_SLIDE_UP = [
    65536, 65595, 65654, 65714, 65773, 65832, 65892, 65951,
    66011, 66071, 66130, 66190, 66250, 66309, 66369, 66429,
]

FINE_SLIDE_DN = [
    65535, 65477, 65418, 65359, 65300, 65241, 65182, 65359,
    65065, 65006, 64947, 64888, 64830, 64772, 64713, 64645,
]

LINEAR_SLIDE_UP = [
    65536,  65773,  66011,  66250,  66489,  66730,  66971,  67213,
    67456,  67700,  67945,  68191,  68438,  68685,  68933,  69183,
    69433,  69684,  69936,  70189,  70443,  70693,  70953,  71210,
    71468,  71726,  71985,  72246,  72507,  72769,  73032,  73297,
    73562,  73828,  74095,  73563,  74632,  74902,  75172,  75444,
    75717,  75991,  76266,  76542,  76819,  77096,  77375,  77655,
    77936,  78218,  78501,  78785,  79069,  79355,  79642,  79930,
    80220,  80510,  80801,  81093,  81386,  81681,  81976,  82273,
    82570,  82869,  83169,  83469,  83771,  84074,  84378,  84683,
    84990,  85297,  85606,  85915,  86226,  86538,  86851,  87165,
    87480,  87796,  88114,  88433,  88752,  89073,  89396,  89719,
    90043,  90369,  90696,  91024,  91353,  91684,  92015,  92348,
    92682,  93017,  93354,  93691,  94030,  94370,  94711,  95054,
    95398,  95743,  96089,  96436,  96784,  97135,  97487,  97839,
    98193,  98548,  98905,  99262,  99621,  99982, 100343, 100706,
   101070, 101436, 101803, 102171, 102540, 102911, 103283, 103657,
   104032, 104408, 104786, 105165, 105545, 105927, 106310, 106694,
   107080, 107468, 107856, 108246, 108638, 109031, 109425, 109821,
   110218, 110617, 111017, 111418, 111821, 112226, 112631, 113039,
   113453, 113858, 114270, 114683, 115098, 115514, 115932, 116351,
   116772, 117194, 117618, 118043, 118470, 118899, 119329, 119760,
   120194, 120628, 121065, 121502, 121942, 122383, 122825, 123270,
   123715, 124163, 124612, 125063, 125515, 125969, 126425, 126882,
   127341, 127801, 128263, 128727, 129193, 129660, 130129, 130600,
   131072, 131546, 132022, 132499, 132978, 133459, 133942, 134427,
   134913, 135399, 135890, 136382, 136875, 137370, 137867, 138366,
   138866, 139368, 139872, 140378, 140886, 141395, 141907, 142420,
   142935, 143452, 143971, 144491, 145014, 145539, 146065, 146593,
   147123, 147655, 148189, 148725, 149263, 149803, 150345, 150889,
   151434, 151982, 152532, 153083, 153637, 154193, 154750, 155310,
   155872, 156435, 157001, 156569, 158139, 158711, 159285, 159861,
   160439, 161019, 161602, 162186, 162773, 163361, 163952, 164545,
   165140,
]

LINEAR_SLIDE_DN = [
    65535, 65300, 65065, 64830, 64596, 64364, 64132, 63901,
    63670, 63441, 63212, 62984, 62757, 62531, 62306, 62081,
    61858, 61635, 61413, 61191, 60971, 60751, 60532, 60314,
    60097, 59880, 59664, 59449, 59235, 59022, 58809, 58597,
    58386, 58176, 57966, 57757, 57549, 57341, 57135, 56929,
    56724, 56519, 56316, 56113, 55911, 55709, 55508, 55308,
    55109, 54910, 54713, 54515, 54319, 54123, 53928, 53734,
    53540, 53347, 53155, 52963, 52773, 52582, 52393, 52204,
    52016, 51829, 51642, 51456, 51270, 51085, 50901, 50718,
    50535, 50353, 50172, 49991, 49811, 49631, 49452, 49274,
    49097, 48920, 48743, 48568, 48393, 48128, 48044, 47871,
    47699, 47527, 47356, 47185, 47015, 46846, 46677, 46509,
    46341, 46174, 46008, 45842, 45677, 45512, 45348, 45185,
    45022, 44859, 44698, 44537, 44376, 44216, 44057, 43898,
    43740, 43582, 43425, 43269, 43113, 42958, 42803, 42649,
    42495, 42342, 42189, 42037, 41886, 41735, 41584, 41434,
    41285, 41136, 40988, 10840, 40639, 40566, 40400, 40253,
    40110, 39965, 39821, 39678, 39535, 39392, 39250, 39109,
    38968, 38828, 38688, 38548, 38409, 38271, 38133, 37996,
    37859, 37722, 37586, 37451, 37316, 37181, 37047, 36914,
    36781, 36648, 36516, 36385, 36254, 36123, 35993, 35863,
    35734, 35605, 35477, 35349, 35221, 35095, 34968, 34842,
    34716, 34591, 34467, 34343, 34219, 34095, 33973, 33850,
    33728, 33607, 33486, 33365, 33245, 33125, 33005, 32887,
    32768, 32650, 32532, 32415, 32298, 32182, 32066, 31950,
    31835, 31720, 31606, 31492, 31379, 31266, 31153, 31041,
    30929, 30817, 30706, 30596, 30485, 30376, 30226, 30157,
    30048, 29940, 29832, 29725, 29618, 29511, 29405, 29299,
    29193, 29088, 28983, 28879, 28774, 28671, 28567, 28464,
    28362, 28260, 28158, 28056, 27955, 27855, 27754, 27654,
    27554, 27455, 27356, 27258, 27159, 27062, 26964, 26867,
    26770, 26674, 26577, 26482, 26386, 26291, 26196, 26102,
    26008,
]

# Vibrato tables: sine(0), ramp-down(1), square(2)  — values -64..64
VIB_SINE = [
     0,  2,  3,  5,  6,  8,  9, 11, 12, 14, 16, 17, 19, 20, 22, 23,
    24, 26, 27, 29, 30, 32, 33, 34, 36, 37, 38, 39, 41, 42, 43, 44,
    45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 56, 57, 58, 59,
    59, 60, 60, 61, 61, 62, 62, 62, 63, 63, 63, 64, 64, 64, 64, 64,
    64, 64, 64, 64, 64, 64, 63, 63, 63, 62, 62, 62, 61, 61, 60, 60,
    59, 59, 58, 57, 56, 56, 55, 54, 53, 52, 51, 50, 49, 48, 47, 46,
    45, 44, 43, 42, 41, 39, 38, 37, 36, 34, 33, 32, 30, 29, 27, 26,
    24, 23, 22, 20, 19, 17, 16, 14, 12, 11,  9,  8,  6,  5,  3,  2,
     0, -2, -3, -5, -6, -8, -9,-11,-12,-14,-16,-17,-19,-20,-22,-23,
   -24,-26,-27,-29,-30,-32,-33,-34,-36,-37,-38,-39,-41,-42,-43,-44,
   -45,-46,-47,-48,-49,-50,-51,-52,-53,-54,-55,-56,-56,-57,-58,-59,
   -59,-60,-60,-61,-61,-62,-62,-62,-63,-63,-63,-64,-64,-64,-64,-64,
   -64,-64,-64,-64,-64,-64,-63,-63,-63,-62,-62,-62,-61,-61,-60,-60,
   -59,-59,-58,-57,-56,-56,-55,-54,-53,-52,-51,-50,-49,-48,-47,-46,
   -45,-44,-43,-42,-41,-39,-38,-37,-36,-34,-33,-32,-30,-29,-27,-26,
   -24,-23,-22,-20,-19,-17,-16,-14,-12,-11, -9, -8, -6, -5, -3, -2,
]
VIB_RAMP = [
    64, 63, 63, 62, 62, 61, 61, 60, 60, 59, 59, 58, 58, 57, 57, 56,
    56, 55, 55, 54, 54, 53, 53, 52, 52, 51, 51, 50, 50, 49, 49, 48,
    48, 47, 47, 46, 46, 45, 45, 44, 44, 43, 43, 42, 42, 41, 41, 40,
    40, 39, 39, 38, 38, 37, 37, 36, 36, 35, 35, 34, 34, 33, 33, 32,
    32, 31, 31, 30, 30, 29, 29, 28, 28, 27, 27, 26, 26, 25, 25, 24,
    24, 23, 23, 22, 22, 21, 21, 20, 20, 19, 19, 18, 18, 17, 17, 16,
    16, 15, 15, 14, 14, 13, 13, 12, 12, 11, 11, 10, 10,  9,  9,  8,
     8,  7,  7,  6,  6,  5,  5,  4,  4,  3,  3,  2,  2,  1,  1,  0,
     0, -1, -1, -2, -2, -3, -3, -4, -4, -5, -5, -6, -6, -7, -7, -8,
    -8, -9, -9,-10,-10,-11,-11,-12,-12,-13,-13,-14,-14,-15,-15,-16,
   -16,-17,-17,-18,-18,-19,-19,-20,-20,-21,-21,-22,-22,-23,-23,-24,
   -24,-25,-25,-26,-26,-27,-27,-28,-28,-29,-29,-30,-30,-31,-31,-32,
   -32,-33,-33,-34,-34,-35,-35,-36,-36,-37,-37,-38,-38,-39,-39,-40,
   -40,-41,-41,-42,-42,-43,-43,-44,-44,-45,-45,-46,-46,-47,-47,-48,
   -48,-49,-49,-50,-50,-51,-51,-52,-52,-53,-53,-54,-54,-55,-55,-56,
   -56,-57,-57,-58,-58,-59,-59,-60,-60,-61,-61,-62,-62,-63,-63,-64,
]
VIB_SQUARE = (
    [64]*128 + [0]*128
)
VIB_TABLES = [VIB_SINE, VIB_RAMP, VIB_SQUARE]

def _muldiv(a, b, c):
    """Integer multiply-divide: (a * b) // c  (MikIT's MMulDiv)."""
    return (a * b) // c if c else 0

def _frq_slide_up(frq, v, linear):
    v = min(v, 255)
    if linear:
        return _muldiv(frq, LINEAR_SLIDE_UP[v], 65536)
    else:
        denom = (1712 * 8363) - frq * v * 4
        if denom <= 0:
            # Amiga period would go ≤0 (very fast slide, e.g. Gxx tone-porta par 0xF0).
            # Return a huge freq so the tone-porta clamp (frq>dest → snap to target) fires,
            # matching C++ period-space wrap+clamp. Without this, frq collapsed to ~50 and
            # stuck (ascent PANFLUTE went silent on every Gxx-F0 row).
            return 1 << 30
        return _muldiv(frq, 1712 * 8363, denom)

def _frq_slide_dn(frq, v, linear):
    v = min(v, 255)
    if linear:
        return _muldiv(frq, LINEAR_SLIDE_DN[v], 65536)
    else:
        return _muldiv(frq, 1712 * 8363, (1712 * 8363) + frq * v * 4)

# ──────────────────────────────────────────────────────────────────────────────
# Data structures
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class ITEnvPoint:
    tick: int
    value: int  # 0-64 for vol, -32..32 for pan, SWORD for pitch

@dataclass
class ITEnvelope:
    enabled: bool = False
    loop_enabled: bool = False
    sustain_enabled: bool = False
    loop_start: int = 0   # index into points
    loop_end: int = 0
    sus_start: int = 0    # index into points (SLB)
    sus_end: int = 0      # index into points (SLE)
    points: List[ITEnvPoint] = field(default_factory=list)

    def value_at_tick(self, t: float, keyon: bool) -> float:
        """Return interpolated envelope value (normalized 0.0-1.0 for vol)."""
        pts = self.points
        if len(pts) < 2:
            return 1.0
        # last point tick
        last_tick = pts[-1].tick
        # apply sustain loop while keyon
        tick = t
        if keyon and self.sustain_enabled and len(pts) > self.sus_end:
            slb = pts[self.sus_start].tick
            sle = pts[self.sus_end].tick
            if sle > slb:
                span = sle - slb
                if tick >= slb:
                    tick = slb + (tick - slb) % span
        # apply normal loop after sustain
        elif self.loop_enabled and len(pts) > self.loop_end:
            lb = pts[self.loop_start].tick
            le = pts[self.loop_end].tick
            if le > lb:
                span = le - lb
                if tick >= lb:
                    tick = lb + (tick - lb) % span
        # clamp to last
        if tick >= last_tick:
            return pts[-1].value / 64.0
        if tick <= pts[0].tick:
            return pts[0].value / 64.0
        # interpolate
        for i in range(len(pts) - 1):
            x0, x1 = pts[i].tick, pts[i+1].tick
            if x0 <= tick <= x1:
                if x1 == x0:
                    return pts[i].value / 64.0
                frac = (tick - x0) / (x1 - x0)
                return (pts[i].value + frac * (pts[i+1].value - pts[i].value)) / 64.0
        return pts[-1].value / 64.0

    def is_done(self, t: float, keyon: bool) -> bool:
        if not self.enabled or len(self.points) < 2:
            return False
        if keyon and self.sustain_enabled:
            return False
        if self.loop_enabled:
            return False
        return t >= self.points[-1].tick

@dataclass
class ITInstrument:
    name: str = ""
    nna: int = 0        # 0=cut 1=continue 2=noteoff 3=notefade
    dct: int = 0        # 0=off 1=note 2=sample 3=instrument
    dca: int = 0        # 0=cut 1=noteoff 2=notefade
    fadeout: int = 0    # 0..1024; per-tick = fadeout/512 of NFC
    global_vol: int = 128  # 0..128
    dfp: int = 0        # default panning; bit7=override
    pps: int = 0        # pan position separation
    ppc: int = 0        # pan position centre (note)
    rv: int = 0         # random volume variation
    rp: int = 0         # random panning variation
    note_to_sample: List[int] = field(default_factory=lambda: [0]*120)
    note_to_note:   List[int] = field(default_factory=lambda: list(range(120)))
    vol_env: ITEnvelope = field(default_factory=ITEnvelope)
    pan_env: ITEnvelope = field(default_factory=ITEnvelope)
    ptc_env: ITEnvelope = field(default_factory=ITEnvelope)

@dataclass
class ITSample:
    name: str = ""
    c5speed: int = 8363    # Hz at C-5
    vol: int = 64          # 0..64
    global_vol: int = 64   # 0..64
    dfp: int = 0           # default panning
    length: int = 0
    loop_start: int = 0
    loop_end: int = 0
    sus_loop_start: int = 0
    sus_loop_end: int = 0
    has_loop: bool = False
    has_sus_loop: bool = False
    bidi_loop: bool = False
    bidi_sus: bool = False
    data: object = None    # numpy array or None
    # Sample vibrato
    vib_speed: int = 0
    vib_depth: int = 0
    vib_rate: int = 0
    vib_type: int = 0

# ──────────────────────────────────────────────────────────────────────────────
# Pattern cell
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class ITCell:
    note: int = 0    # 0=empty, 1-119=note, 254=cut, 255=noteoff
    inst: int = 0    # 0=empty
    vol: int = 255   # 255=empty; 0-64=set vol; 65-74=vol slide up; etc.
    eff: int = 0     # 0=none; 1=A..25=Y
    par: int = 0
    has_note: bool = False
    has_inst: bool = False
    has_vol: bool = False
    has_eff: bool = False

# ──────────────────────────────────────────────────────────────────────────────
# Voice (virtual channel) state — mirrors ITVIRTCH
# ──────────────────────────────────────────────────────────────────────────────

class ITVoice:
    def __init__(self, vid):
        self.vid = vid          # unique voice ID assigned at creation
        self.owner = -1         # column index that owns this voice (-1 = free)
        self.active = False
        self.background = True
        self.note = 0
        self.inst_idx = 0       # 1-based; 0 = none
        self.smp_idx = 0        # 1-based; 0 = none
        self.inst: Optional[ITInstrument] = None
        self.smp: Optional[ITSample] = None
        # Volume components
        self.nfc = 0            # note fade component 0..1024
        self.sv = 0             # sample global vol 0..64
        self.iv = 0             # instrument global vol 0..128
        self.cv = 0             # channel vol 0..64
        self.np = 32            # note panning 0..64
        self.vol = 0            # current column volume 0..64
        self.frq = 0            # current frequency (Hz-ish, MikIT units)
        self.vev = 64           # vol envelope value 0..64
        # Envelope processors (tick counters)
        self.env_tick_vol = 0.0
        self.env_tick_pan = 0.0
        self.env_tick_ptc = 0.0
        self.keyon = False
        self.dofade = False
        self.cut = False
        self.kick = False
        self.start_offset = 0
        # Sample playback tracking for timeline
        self.trigger_abs_tick = 0    # absolute tick when current note started
        self.trigger_samp_pos = 0    # sample position at trigger
        # Vibrato (sample-level)
        self.vibrunp = 0
        self.vibrund = 0

    def reset_for_new_note(self, abs_tick):
        self.nfc = 1024
        self.env_tick_vol = 0.0
        self.env_tick_pan = 0.0
        self.env_tick_ptc = 0.0
        self.keyon = True
        self.dofade = False
        self.cut = False
        self.vibrunp = 0
        self.vibrund = 0
        self.trigger_abs_tick = abs_tick
        self.trigger_samp_pos = self.start_offset

    def get_final_vol(self, run_gv):
        """Compute final output volume in 0-255 range (MikIT formula)."""
        if not self.active or self.cut:
            return 0
        endvol = run_gv          # 128
        endvol *= self.sv        # 64
        endvol *= self.iv        # 128
        endvol *= self.cv        # 64
        endvol >>= 17            # → 512 max
        endvol *= self.vol       # 64
        endvol *= self.vev       # 64
        endvol *= self.nfc       # 1024
        if endvol > 0:
            endvol //= 8421504   # → 255 max
        return min(255, max(0, endvol))

    def get_final_freq(self):
        """Return frequency in Hz (float)."""
        return float(self.frq)

    def advance_envelopes(self):
        """Advance envelope ticks by 1."""
        if self.inst and self.inst.vol_env.enabled:
            if self.keyon and self.inst.vol_env.sustain_enabled:
                pts = self.inst.vol_env.points
                if pts and self.env_tick_vol < pts[-1].tick:
                    sus_e = pts[self.inst.vol_env.sus_end].tick if len(pts) > self.inst.vol_env.sus_end else 999999
                    if self.env_tick_vol < sus_e:
                        self.env_tick_vol += 1
                    # Hold at sustain end point
            else:
                self.env_tick_vol += 1
        if self.inst and self.inst.pan_env.enabled:
            self.env_tick_pan += 1
        if self.inst and self.inst.ptc_env.enabled:
            self.env_tick_ptc += 1

    def update_vev(self):
        if self.inst and self.inst.vol_env.enabled:
            v = self.inst.vol_env.value_at_tick(self.env_tick_vol, self.keyon)
            self.vev = int(v * 64)
        else:
            self.vev = 64

    def do_nna(self, nna_action):
        """Apply NNA action (0=cut,1=continue,2=noteoff,3=fade)."""
        self.background = True
        self.owner = -1
        if nna_action == 0:
            self.cut = True
            self.active = False
        elif nna_action == 1:
            pass  # continue
        elif nna_action == 2:
            self.keyon = False
        elif nna_action == 3:
            self.dofade = True

# ──────────────────────────────────────────────────────────────────────────────
# Column (channel) state — mirrors ITCOLUMN
# ──────────────────────────────────────────────────────────────────────────────

class ITColumn:
    def __init__(self, col_idx, engine):
        self.col = col_idx
        self.eng = engine        # reference to ITPlayer
        self.voice: Optional[ITVoice] = None
        # Persistent column state
        self.note = 0
        self.inst = 0
        self.smp = 0
        self.smpnote = 0
        self.vol = 64
        self.frq = 0
        self.cv = 64             # channel volume
        self.cp = 32             # channel panning (default centre)
        self.np = 32             # note panning
        self.kick = False
        self.retrig = False
        self.own_vol = False
        self.own_frq = False
        self.own_ofs = False
        self.ovol = 0
        self.ofrq = 0
        self.start_offset = 0
        self.dest_frq = 0
        # Effect memory
        self.volslidespd = 0
        self.chvolslidespd = 0
        self.pitchslidespd = 0
        self.panslidespd = 0
        self.temposlidespd = 0
        self.gvolslidespd = 0
        self.vvolslidespd = 0
        self.vibspd = 0
        self.vibdpt = 0
        self.vibtyp = 0
        self.vibptr = 0
        self.trmspd = 0
        self.trmdpt = 0
        self.trmtyp = 0
        self.trmptr = 0
        self.tremorspd = 0
        self.tremorptr = 0
        self.arpeggio = 0
        self.qspeed = 0
        self.qptr = 0
        self.sfxdata = 0
        self.loopback_point = 0
        self.loopback_count = 0
        # IT resonant filter state (IFC/IFR instrument defaults + Zxx automation)
        self.filt_cutoff = 127
        self.filt_reson  = 0
        # Current row note data
        self.cell = ITCell()
        self.tick = 0

    def find_smp_note_freq(self):
        """Resolve sample, transposed note, and frequency for current inst+note."""
        eng = self.eng
        if self.inst > 0 and self.inst <= len(eng.instruments):
            i = eng.instruments[self.inst - 1]
            note_idx = max(0, min(119, self.note))  # IT notes are 0-based, 0=C-0 .. 119=B-9
            raw_smp = i.note_to_sample[note_idx]
            raw_note = i.note_to_note[note_idx]
            self.smp = raw_smp
            self.smpnote = raw_note
            # Frequency
            if 0 <= raw_note < 120:
                self.frq = PITCH_TABLE[raw_note]
            else:
                self.frq = PITCH_TABLE[60]
            if self.smp and self.smp <= len(eng.samples):
                s = eng.samples[self.smp - 1]
                self.frq = _muldiv(self.frq, s.c5speed, 65536)
            # Panning
            self.np = self.cp
            if self.smp and self.smp <= len(eng.samples):
                s = eng.samples[self.smp - 1]
                if s.dfp & 0x80:
                    self.np = s.dfp & 0x7F
                else:
                    if i.dfp & 0x80:  # bit7=1 → instrument default pan enabled
                        self.np = i.dfp & 0x7F
                    # PAN-PITCH FIX: C++ uses `(SWORD)note - (SWORD)i->PPC`, NO -1.
                    # Same 0-based note convention as porta destfrq (above).
                    t = self.np + (((self.note - i.ppc) * i.pps) >> 3)
                    self.np = max(0, min(64, t))

    def process_tick0(self, abs_tick):
        """Row-start processing (tick == 0 only, or Sxd note-delay)."""
        cell = self.cell
        # Sxd note delay: only fire if tick == note_delay_val
        if cell.has_eff and cell.eff == 19 and (cell.par >> 4) == 0xD:
            if self.tick != (cell.par & 0xF):
                return
        else:
            if self.tick != 0:
                return

        doing_slide = False
        # Check for tone portamento (vol col G, or effect G)
        is_porta = (
            (cell.has_vol and 193 <= cell.vol <= 202) or
            (cell.has_eff and cell.eff == 7)
        )
        if is_porta and cell.has_note and cell.note <= 119:
            doing_slide = True
            slide_ins = self.inst
            if cell.has_inst:
                slide_ins = cell.inst
            if slide_ins > 0 and slide_ins <= len(self.eng.instruments):
                ii = self.eng.instruments[slide_ins - 1]
                # NOTE-INDEX FIX: C++ uses notesample[n.note].sample — direct 0..119 index,
                # NO -1 (the IT pattern note byte is already 0-based: 0=C-0, 60=C-5).
                # Previous `cell.note - 1` landed porta destfrq one semitone low — audible
                # detune on every Gxy row (jeff.it Panflute rows 2,4,36,38,40,42,46,48...).
                ni = max(0, min(119, cell.note))
                raw_smp = ii.note_to_sample[ni]
                raw_note = ii.note_to_note[ni]
                if raw_smp and raw_smp <= len(self.eng.samples):
                    self.dest_frq = _muldiv(PITCH_TABLE[raw_note],
                                            self.eng.samples[raw_smp - 1].c5speed, 65536)
                else:
                    self.dest_frq = 0
                    cell.par = 0
            if not self.voice:
                doing_slide = False

        # Note column
        if cell.has_note:
            if cell.note == 255:      # note-off
                if self.voice:
                    self.voice.keyon = False
            elif cell.note == 254:    # note-cut
                if self.voice:
                    self.voice.cut = True
            elif cell.note <= 119:
                if not doing_slide:
                    self.note = cell.note
                    self.kick = True
                    self.find_smp_note_freq()

        # Instrument column
        if cell.has_inst and cell.inst <= len(self.eng.instruments):
            self.inst = cell.inst
            if not doing_slide and cell.has_note:
                self.kick = True
                self.find_smp_note_freq()
                self.tremorptr = 0
                self.vibptr = 0
                self.trmptr = 0
                # Load IFC/IFR from instrument on note trigger
                _ii = self.eng.instruments[self.inst - 1]
                self.filt_cutoff = getattr(_ii, 'ifc', 127)
                self.filt_reson  = getattr(_ii, 'ifr', 0)
                self.qptr = 0
            # A sample/instrument number with NO note still selects that sample
            # and resets the channel volume to ITS default (ProTracker, and
            # MikIT's C++ does this). self.smp is only refreshed inside
            # find_smp_note_freq(), which runs on note rows ONLY -- so without
            # this, a bare sample number re-applied the PREVIOUS sample's
            # volume. pink_-_summertime ch4 cycles samples 3,4,5,6,7 (vols
            # 64,32,32,32,32) with notes only on every 6th row: the C++ engine
            # halves the level between notes, the port held it flat, and that
            # missing 6 dB step IS the per-note envelope.
            if not (not doing_slide and cell.has_note):
                _i = self.eng.instruments[self.inst - 1]
                _ni = max(0, min(119, self.note))
                _rs = _i.note_to_sample[_ni]
                if _rs:
                    self.smp = _rs
            if self.smp and self.smp <= len(self.eng.samples):
                self.vol = self.eng.samples[self.smp - 1].vol

        # Volume column set-vol
        if cell.has_vol:
            if cell.vol <= 64:
                self.vol = cell.vol
            elif 128 <= cell.vol <= 192:
                self.cp = cell.vol - 128
                self.np = self.cp

        # Safety: don't kick with no sample
        if self.inst == 0 or self.smp == 0:
            self.kick = False
        if self.inst > len(self.eng.instruments) or self.smp > len(self.eng.samples):
            self.kick = False

    # ── Effect helpers ────────────────────────────────────────────────────────

    def _vol_slide_up(self, v):
        self.vol = min(64, self.vol + v)

    def _vol_slide_dn(self, v):
        self.vol = max(0, self.vol - v)

    def _frq_up(self, v):
        self.frq = _frq_slide_up(self.frq, v, self.eng.linear_freq)

    def _frq_dn(self, v):
        self.frq = _frq_slide_dn(self.frq, v, self.eng.linear_freq)

    def _pan_left(self, v):
        self.np = max(0, self.np - v)

    def _pan_right(self, v):
        self.np = min(64, self.np + v)

    def do_vibrato(self):
        self.own_frq = True
        vtyp = self.vibtyp & 3
        if vtyp < 3:
            val = VIB_TABLES[vtyp][self.vibptr & 0xFF]
        else:
            import random
            val = random.randint(-64, 64)
        val = val * self.vibdpt >> 8   # C++ MikIT: val*=vibdpt; val>>=8 (arithmetic, floors)
        self.ofrq = self.frq
        if val:
            if self.eng.linear_freq:
                # IT linear slides: positive val raises pitch.
                self.ofrq = (_frq_slide_up(self.frq, val, True) if val > 0
                             else _frq_slide_dn(self.frq, -val, True))
            else:
                # AMIGA (MOD/S3M non-linear). C++ MikIT DoVibrato uses ONE
                # formula for BOTH signs, with val (signed) in the DENOMINATOR:
                #   ofrq = MMulDiv(frq, 1712*8363, (1712*8363) + (frq*val*8))
                # so a POSITIVE val LOWERS the frequency -- period domain.
                # Routing it through slide_up/slide_dn applied the IT/linear
                # convention and INVERTED the wobble: measured on
                # pink_-_summertime ch1 at 6.0 s, C++ swings 740.5 -> 745.4 Hz
                # while the port swung 740.5 -> 734.3 Hz.
                _k = 1712 * 8363
                _den = _k + int(self.frq) * val * 8
                if _den > 0:
                    self.ofrq = _muldiv(int(self.frq), _k, _den)
        self.vibptr = (self.vibptr + (self.vibspd << 2)) & 0xFF

    # ── Effect dispatch ───────────────────────────────────────────────────────

    def effects(self):
        cell = self.cell
        tick = self.tick

        # Volume column effects as Impulse Tracker plays them (ITTECH; v2.1, user 12-20 "Fix them here": a/b slid every
        # tick and c/d once, e/f set the vibrato depth / speed): a / b (65-74 / 75-84) fine volume slide up / down on
        # tick 0, c / d (85-94 / 95-104) volume slide up / down on the other ticks, x = 0 repeats the last a-d value;
        # e / f (105-114 / 115-124) pitch slide down / up by x * 4 on the ticks after the first (x = 0: the E / F
        # memory); g tone portamento; h vibrato depth
        if cell.has_vol:
            v = cell.vol
            if 65 <= v <= 104:
                x = (v - 65) % 10
                if x: self.vvolslidespd = x
                else: x = self.vvolslidespd
                if v <= 74:   self._eff_fine_vol_up(x)
                elif v <= 84: self._eff_fine_vol_dn(x)
                elif v <= 94: self._eff_vol_slide_up(x)
                else:         self._eff_vol_slide_dn(x)
            elif 105 <= v <= 124:
                x = (v - 105) % 10
                if self.tick == 0:
                    if x: self.pitchslidespd = x << 2
                elif v <= 114: self._frq_dn(self.pitchslidespd)
                else:          self._frq_up(self.pitchslidespd)
            elif 193 <= v <= 202: self._eff_porta(v - 193, cell.par if cell.has_eff and cell.eff == 7 else None)
            elif 203 <= v <= 212: self._eff_vib_noteoff(v - 203)

        if not cell.has_eff:
            return

        eff = cell.eff
        par = cell.par

        if eff == 1:   self._eff_A(par)   # Set speed
        elif eff == 2: self._eff_B(par)   # Jump to order
        elif eff == 3: self._eff_C(par)   # Break to row
        elif eff == 4: self._eff_D(par)   # Vol slide
        elif eff == 5: self._eff_E(par)   # Pitch slide down
        elif eff == 6: self._eff_F(par)   # Pitch slide up
        elif eff == 7: self._eff_G(par)   # Tone portamento
        elif eff == 8: self._eff_H(par)   # Vibrato
        elif eff == 9: self._eff_I(par)   # Tremor
        elif eff == 10: self._eff_J(par)  # Arpeggio
        elif eff == 11:                   # K = H00 + D
            self.do_vibrato()
            self._eff_D(par)
        elif eff == 12:                   # L = G00 + D
            self._eff_G(0)
            self._eff_D(par)
        elif eff == 13: self._eff_M(par)  # Set channel vol
        elif eff == 14: self._eff_N(par)  # Slide channel vol
        elif eff == 15: self._eff_O(par)  # Sample offset
        elif eff == 16: self._eff_P(par)  # Pan slide
        elif eff == 17: self._eff_Q(par)  # Retrig
        elif eff == 18: self._eff_R(par)  # Tremolo
        elif eff == 19: self._eff_S(par)  # Special
        elif eff == 20: self._eff_T(par)  # Tempo
        elif eff == 21: self._eff_U(par)  # Fine vibrato
        elif eff == 22: self._eff_V(par)  # Set global vol
        elif eff == 23: self._eff_W(par)  # Slide global vol
        elif eff == 24: self._eff_X(par)  # Set pan
        elif eff == 25: self._eff_Y(par)  # Panbrello
        elif eff == 26: self._eff_Z(par)  # Filter / MIDI macro (Zxx)

    def _eff_Z(self, par):
        """Zxx: IT filter automation. Z00-Z7F = set cutoff, Z80-ZFF = set resonance."""
        if par < 0x80:
            self.filt_cutoff = par & 0x7F        # 0-127
        else:
            self.filt_reson  = (par - 0x80) & 0x7F  # 0-127

    def post_effects(self):
        cell = self.cell
        if cell.has_eff and cell.eff == 19:
            self._post_S(cell.par)

    # ── Individual effects (MikIT mmod_it2.cpp) ───────────────────────────────

    def _eff_A(self, par):
        if self.tick == 0 and par:
            self.eng.speed = par

    def _eff_B(self, par):
        if self.tick == 0:
            self.eng.order_jump = par + 1

    def _eff_C(self, par):
        if self.tick == 0:
            self.eng.break_to_row = par + 1

    def _eff_D(self, par):
        if self.tick == 0 and par:
            self.volslidespd = par
        hi = (self.volslidespd >> 4) & 0xF
        lo = self.volslidespd & 0xF
        if self.tick == 0:
            if hi == 0xF:
                if lo: self._vol_slide_dn(lo)
                else:  self._vol_slide_up(0xF)
            elif lo == 0xF:
                if hi: self._vol_slide_up(hi)
                else:  self._vol_slide_dn(0xF)
        else:
            if hi == 0:   self._vol_slide_dn(lo)
            elif lo == 0: self._vol_slide_up(hi)

    def _eff_E(self, par):
        if self.tick == 0 and par:
            self.pitchslidespd = par
        hi = (self.pitchslidespd >> 4) & 0xF
        lo = self.pitchslidespd & 0xF
        if self.tick == 0:
            if hi == 0xF:
                self._frq_dn(lo)
            elif hi == 0xE:
                if self.eng.linear_freq:
                    self.frq = _muldiv(self.frq, FINE_SLIDE_DN[lo], 65536)
                else:
                    # S3M/MOD Amiga extra-fine porta-down = MMODULE_MOD::DoS3MSlideDn:
                    # tmpperiod += lo  (NOT lo<<2 like fine/normal). On a high note
                    # (small period) this is a big pitch drop; the IT linear table gave
                    # a fixed ~0.36% → "wrong notes" (ascent PANFLUTE never fell).
                    self.frq = _muldiv(self.frq, 1712 * 8363, (1712 * 8363) + self.frq * lo)
        else:
            if hi < 0xE:
                self._frq_dn(self.pitchslidespd)

    def _eff_F(self, par):
        if self.tick == 0 and par:
            self.pitchslidespd = par
        hi = (self.pitchslidespd >> 4) & 0xF
        lo = self.pitchslidespd & 0xF
        if self.tick == 0:
            if hi == 0xF:
                self._frq_up(lo)
            elif hi == 0xE:
                if self.eng.linear_freq:
                    self.frq = _muldiv(self.frq, FINE_SLIDE_UP[lo], 65536)
                else:
                    # S3M/MOD Amiga extra-fine porta-up = MMODULE_MOD::DoS3MSlideUp:
                    # tmpperiod -= lo  (NOT lo<<2 like fine/normal).
                    self.frq = _muldiv(self.frq, 1712 * 8363, (1712 * 8363) - self.frq * lo)
        else:
            if hi < 0xE:
                self._frq_up(self.pitchslidespd)

    def _eff_G(self, par):
        if self.tick == 0 and par:
            self.pitchslidespd = par
        if not self.dest_frq:
            return
        if self.tick:
            if self.frq < self.dest_frq:
                self._frq_up(self.pitchslidespd)
                if self.frq > self.dest_frq:
                    self.frq = self.dest_frq
            elif self.frq > self.dest_frq:
                self._frq_dn(self.pitchslidespd)
                if self.frq < self.dest_frq:
                    self.frq = self.dest_frq

    def _eff_H(self, par):
        if self.tick == 0:
            if par >> 4:   self.vibspd = par >> 4
            if par & 0xF:  self.vibdpt = (par & 0xF) << 2
        self.do_vibrato()

    def _eff_I(self, par):
        if self.tick == 0 and par:
            self.tremorspd = par
        on  = max(1, self.tremorspd >> 4)
        off = max(1, self.tremorspd & 0xF)
        self.tremorptr %= (on + off)
        self.ovol = self.vol if self.tremorptr < on else 0
        self.tremorptr += 1
        self.own_vol = True

    def _eff_J(self, par):
        if self.tick == 0 and par:
            self.arpeggio = par
        phase = self.tick % 3
        if phase == 1:
            self.ofrq = _muldiv(self.frq, LINEAR_SLIDE_UP[16 * (self.arpeggio >> 4)], 65536)
            self.own_frq = True
        elif phase == 2:
            self.ofrq = _muldiv(self.frq, LINEAR_SLIDE_UP[16 * (self.arpeggio & 0xF)], 65536)
            self.own_frq = True

    def _eff_M(self, par):
        if self.tick == 0 and par <= 64:
            self.cv = par

    def _eff_N(self, par):
        if self.tick == 0 and par:
            self.chvolslidespd = par
        hi = (self.chvolslidespd >> 4) & 0xF
        lo = self.chvolslidespd & 0xF
        if self.tick == 0:
            if hi == 0xF:
                self.cv = max(0, self.cv - lo)
            elif lo == 0xF:
                self.cv = min(64, self.cv + hi)
        else:
            if hi == 0:   self.cv = max(0, self.cv - lo)
            elif lo == 0: self.cv = min(64, self.cv + hi)

    def _eff_O(self, par):
        if self.tick == 0 and par:
            self.start_offset = par << 8
        self.own_ofs = True

    def _eff_P(self, par):
        if self.tick == 0 and par:
            self.panslidespd = par
        hi = (self.panslidespd >> 4) & 0xF
        lo = self.panslidespd & 0xF
        if self.tick == 0:
            if hi == 0xF: self._pan_right(lo)
            elif lo == 0xF: self._pan_left(hi)
        else:
            if hi == 0:   self._pan_right(lo)
            elif lo == 0: self._pan_left(hi)
        self.cp = self.np

    def _eff_Q(self, par):
        if self.tick == 0 and par:
            self.qspeed = par
        qtyp = self.qspeed >> 4
        qspd = self.qspeed & 0xF
        val = self.vol
        if self.qptr >= qspd:
            vol_mods = {1:-1,2:-2,3:-4,4:-8,5:-16,6:None,7:None,9:1,10:2,11:4,12:8,13:16,14:None,15:None}
            if qtyp in vol_mods:
                dm = vol_mods[qtyp]
                if dm is not None:
                    val += dm
                elif qtyp == 6:
                    val = val * 2 // 3
                elif qtyp == 7:
                    val >>= 1
                elif qtyp == 14:
                    val = val * 3 >> 1
                elif qtyp == 15:
                    val <<= 1
            val = max(0, min(64, val))
            self.qptr = 0
            self.kick = True
            self.retrig = True
        self.qptr += 1
        self.vol = val

    def _eff_R(self, par):
        if self.tick == 0:
            if par >> 4:  self.trmspd = par >> 4
            if par & 0xF: self.trmdpt = par & 0xF
        vtyp = self.trmtyp & 3
        if vtyp < 3:
            val = VIB_TABLES[vtyp][self.trmptr & 0xFF]
        else:
            import random
            val = random.randint(-64, 64)
        val = val * self.trmdpt >> 6
        self.ovol = max(0, min(64, self.vol + val))
        self.own_vol = True
        self.trmptr = (self.trmptr + (self.trmspd << 2)) & 0xFF

    def _eff_S(self, par):
        hi = (par >> 4) & 0xF
        lo = par & 0xF
        if self.tick == 0:
            if hi == 0xB:   # pattern loop
                if lo == 0:
                    self.loopback_point = self.eng.row
                else:
                    # inside the CURRENT pattern (v2.1, user 12-20 "Fix them here": break_to_row also moved to the
                    # next order); a finished loop moves the loop start to the next row, as Impulse Tracker
                    if self.loopback_count == 0:
                        self.loopback_count = lo
                        self.eng.loop_to_row = self.loopback_point + 1
                    else:
                        self.loopback_count -= 1
                        if self.loopback_count > 0:
                            self.eng.loop_to_row = self.loopback_point + 1
                        else:
                            self.loopback_point = self.eng.row + 1
            elif hi == 0xC:   # note cut at tick lo
                pass  # handled in post
            elif hi == 0xD:   # note delay at tick lo
                pass  # handled in process_tick0
            elif hi == 0x8:   # S8x: set channel pan (x: 0=left .. 15=right)
                # WAS MISSING → every S8 set-pan was silently dropped, leaving
                # channels at their hard-L/R defaults instead of the song's pans
                # (the per-voice L/R imbalance vs C++ MikIT). Mirror _eff_X.
                self.cp = (lo * 64 + 7) // 15   # 0-15 → 0-64  (= round(lo*64/15))
                self.np = self.cp

    def _post_S(self, par):
        hi = (par >> 4) & 0xF
        lo = par & 0xF
        if hi == 0xC and self.tick == lo:
            if self.voice:
                self.voice.cut = True

    def _eff_T(self, par):
        # T0x / T1x slide the tempo down / up by x on every tick after the first, T00 repeats the last slide, as
        # Impulse Tracker (v2.1, user 12-20 "Fix them here": slid once per row, T00 did nothing)
        if par >= 0x20:
            if self.tick == 0:
                self.eng.tempo = par
            return
        if self.tick == 0:
            if par:
                self.temposlidespd = par
            return
        if self.temposlidespd >> 4 == 1:
            self.eng.tempo = min(255, self.eng.tempo + (self.temposlidespd & 0xF))
        elif self.temposlidespd:
            self.eng.tempo = max(32, self.eng.tempo - (self.temposlidespd & 0xF))

    def _eff_U(self, par):
        if self.tick == 0:
            if par >> 4:  self.vibspd = par >> 4
            if par & 0xF: self.vibdpt = par & 0xF
        self.do_vibrato()

    def _eff_V(self, par):
        if self.tick == 0:
            self.eng.run_gv = max(0, min(128, par))

    def _eff_W(self, par):
        if self.tick == 0 and par:
            self.gvolslidespd = par
        hi = (self.gvolslidespd >> 4) & 0xF
        lo = self.gvolslidespd & 0xF
        if self.tick == 0:
            if hi == 0xF: self.eng.run_gv = min(128, self.eng.run_gv + lo)
            elif lo == 0xF: self.eng.run_gv = max(0, self.eng.run_gv - hi)
        else:
            if hi == 0:   self.eng.run_gv = max(0, self.eng.run_gv - lo)
            elif lo == 0: self.eng.run_gv = min(128, self.eng.run_gv + hi)

    def _eff_X(self, par):
        if self.tick == 0:
            self.cp = max(0, min(64, par))
            self.np = self.cp

    def _eff_Y(self, par):
        # Panbrello is not played; it no longer writes the vibrato speed / depth either (v2.1, user 12-20 "Fix them here":
        # a later H00 / K / volume-column h took Yxy's values)
        return

    # Vol-column effect sub-dispatchers
    def _eff_vol_slide_up(self, v):
        if self.tick: self._vol_slide_up(v)

    def _eff_vol_slide_dn(self, v):
        if self.tick: self._vol_slide_dn(v)

    def _eff_fine_vol_up(self, v):
        if self.tick == 0: self._vol_slide_up(v)

    def _eff_fine_vol_dn(self, v):
        if self.tick == 0: self._vol_slide_dn(v)

    def _eff_vib_depth(self, v):
        if self.tick == 0: self.vibdpt = v << 2
        self.do_vibrato()

    def _eff_vib_speed(self, v):
        if self.tick == 0: self.vibspd = v
        self.do_vibrato()

    _VC_PORTA = (0, 1, 4, 8, 16, 32, 64, 96, 128, 255)   # IT volume column g0-g9 -> tone portamento speed

    def _eff_porta(self, v, override_par):
        # vol-col portamento gx: the speed is IT's table [x] (v2.1, user 12-20 "Fix them here": was x), g0 = memory
        spd = override_par if override_par is not None else (self._VC_PORTA[v] if v else self.pitchslidespd)
        self._eff_G(spd)

    def _eff_vib_noteoff(self, v):
        self._eff_H(v)

# ──────────────────────────────────────────────────────────────────────────────
# Voice segment (timeline output)
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class VoiceSegment:
    """One contiguous note-on event on a virtual voice."""
    voice_id: int         # unique voice ID
    channel: int          # physical channel index (-1 = NNA ghost)
    start_tick: int       # absolute tick when note triggered
    end_tick: int         # absolute tick when voice became silent (-1 = ongoing)
    sample_idx: int       # 0-based sample index
    # Per-tick state list: [(abs_tick, freq_hz, vol_f, pan_f, samp_pos)]
    # tick_states[0] is always at start_tick
    tick_states: List[tuple] = field(default_factory=list)
    # Derived loop info (from sample)
    loop_start: int = 0
    loop_end: int = 0
    loop_type: int = 0    # 0=none 1=fwd 2=bidi
    instr_idx: int = -1   # 0-based IT instrument index (-1 = none / S3M sample mode)

# ──────────────────────────────────────────────────────────────────────────────
# Main player engine
# ──────────────────────────────────────────────────────────────────────────────

class ITPlayer:
    """
    Tick-accurate IT/XM/S3M player engine.
    Call run() to simulate the song and return the voice timeline.
    """
    MAX_VOICES = 64

    def __init__(self):
        self.instruments: List[ITInstrument] = []
        self.samples: List[ITSample] = []
        self.patterns: List[List[List[ITCell]]] = []  # [pat][row][ch]
        self.orders: List[int] = []
        self.num_channels = 0
        self.initial_speed = 6
        self.initial_tempo = 125
        self.global_volume = 128   # IT header GV
        self.mix_volume = 128      # IT header MV
        self.title = ""            # IT header song name (bytes 4..29)
        self.linear_freq = True    # IT_LINEAR_FREQ flag
        self.channel_pan: List[int] = []   # 0-64 per channel
        self.channel_vol: List[int] = []   # 0-64 per channel

        # Runtime state
        self.speed = 6
        self.tempo = 125
        self.tick = 0
        self.row = 0
        self.song_pos = 0
        self.abs_tick = 0
        self.run_gv = 128
        self.order_jump = 0
        self.break_to_row = 0
        self.loop_to_row = 0    # SBx: row + 1 in the CURRENT pattern (v2.1)
        self.pattern_delay = 0
        self.pattern_del_rq = 0

        self.voices: List[ITVoice] = []
        self.columns: List[ITColumn] = []
        self._next_vid = 0
        self._next_seg_id = 0            # unique per note-on event
        self._voice_segs: dict = {}      # seg_id -> VoiceSegment (in progress)
        self._voice_seg_id: dict = {}    # vid -> current seg_id
        self._finished_segs: List[VoiceSegment] = []

    def _alloc_voice(self) -> ITVoice:
        vid = self._next_vid
        self._next_vid += 1
        v = ITVoice(vid)
        return v

    def _find_least_active(self) -> Optional[ITVoice]:
        """Find free or lowest-NFC background voice (MikIT vFindLeastActive)."""
        best = None
        best_nfc = 0xFFFF
        for v in self.voices:
            if not v.active:
                return v
            if v.background and v.nfc < best_nfc:
                best_nfc = v.nfc
                best = v
        return best

    def _do_nna(self, col: ITColumn):
        """Handle NNA when a new note triggers on a column that already has a voice."""
        v = col.voice
        if v is None:
            return
        if not v.active:
            return
        # Move old voice to background via its instrument's NNA
        nna = v.inst.nna if v.inst else 0
        v.do_nna(nna)
        # Close segment for this voice so it records the actual end_tick
        # (it will naturally end when it fades; we mark approximate end here)

    def _find_or_steal_voice(self) -> Optional[ITVoice]:
        v = self._find_least_active()
        if v is None and self.voices:
            # steal the oldest background voice
            bg = [x for x in self.voices if x.background]
            if bg:
                v = min(bg, key=lambda x: x.trigger_abs_tick)
        return v

    def _dup_check(self, col: ITColumn):
        """Duplicate Check (MikIT DuplicateCheck)."""
        if not col.inst or col.inst > len(self.instruments):
            return
        inst = self.instruments[col.inst - 1]
        if inst.dct == 0:
            return
        for v in self.voices:
            if not v.active or not v.background:
                continue
            if v.owner != col.col:
                continue
            if v.inst_idx != col.inst:
                continue
            if inst.dct == 1 and v.note != col.note:
                continue
            if inst.dct == 2 and v.smp_idx != col.smp:
                continue
            v.do_nna(inst.dca)

    def _start_segment(self, v: ITVoice, col: ITColumn):
        """Begin recording a VoiceSegment for this voice (new note-on event)."""
        # Close any previous segment on this voice first
        self._close_segment(v)
        if v.smp_idx == 0 or v.smp_idx > len(self.samples):
            return
        smp = self.samples[v.smp_idx - 1]
        lt = 0
        if smp.has_loop:
            lt = 2 if smp.bidi_loop else 1
        seg_id = self._next_seg_id
        self._next_seg_id += 1
        seg = VoiceSegment(
            voice_id=seg_id,           # unique per note-on, not per physical voice
            channel=col.col if col else -1,
            start_tick=self.abs_tick,
            end_tick=-1,
            sample_idx=v.smp_idx - 1,
            loop_start=smp.loop_start,
            loop_end=smp.loop_end,
            loop_type=lt,
            instr_idx=col.inst - 1 if col and col.inst and col.inst > 0 else -1,
        )
        self._voice_segs[seg_id] = seg
        self._voice_seg_id[v.vid] = seg_id

    def _close_segment(self, v: ITVoice):
        seg_id = self._voice_seg_id.pop(v.vid, None)
        if seg_id is not None:
            seg = self._voice_segs.pop(seg_id, None)
            if seg:
                seg.end_tick = self.abs_tick
                self._finished_segs.append(seg)

    def _snapshot_voice(self, v: ITVoice, col: ITColumn):
        """Record current voice state into the active segment."""
        seg_id = self._voice_seg_id.get(v.vid)
        if seg_id is None:
            return
        seg = self._voice_segs.get(seg_id)
        if seg is None:
            return
        # Compute final volume as float 0-1
        vol_255 = v.get_final_vol(self.run_gv)
        vol_f = vol_255 / 255.0
        # IT HEADER MIX VOLUME (MV, byte 0x31, 0..128) — was PARSED at load
        # (player.mix_volume) and then NEVER APPLIED anywhere, so a song that
        # authored a quiet mix rendered at full scale and clipped into gross
        # distortion. Most ITs ship MV≈128 (no-op), which is why this hid for
        # so long; Stop.SymMOD ships MV=16 and played ~8x too hot.
        # ITTECH.TXT: MV scales the final mix, independent of global volume.
        _mv = getattr(self, 'mix_volume', 128)
        if _mv != 128:
            # MV is a HEADROOM control, not a loudness control: it is global
            # (identical for every voice), so it cannot change balance — only
            # absolute level. Ignoring it entirely made hot songs clip into
            # distortion; honouring it literally makes them far too quiet
            # (MV=48 -> 37.5%), because a real player normalises afterwards and
            # we have no such make-up stage before the limiter.
            # Compromise: sqrt curve — takes most of the clipping headroom back
            # while keeping the song at a usable level (MV=48 -> 0.61 instead of
            # 0.375; MV=16 -> 0.35 instead of 0.125). Downstream maximizer/
            # soft-limiter handles what remains.
            _mvf = max(0, min(128, _mv)) / 128.0
            vol_f *= _mvf ** 0.5
        # Pan: NP 0-64 → 0.0-1.0
        pan_f = v.np / 64.0
        if getattr(self, 's3m_mono', False):
            pan_f = 0.5   # S3M master-vol bit7 clear = mono: ST3 ignores ALL panning (L/R defaults + S8x)
        freq_hz = float(v.frq)
        # --- sample AUTO-VIBRATO — EXACT mikIT port (mmod_it0.cpp voice Update) --------
        # mikIT READ ViS/ViD/ViR/ViT (load_it_native ~1585) but NEVER applied them, so
        # auto-vibrato samples played dead-flat (jeff.it "Panflute"/sample 3: S24 D5 R32,
        # the flute that cues ~0:50). The C++ does, per tick, on the post-pitch-env freq:
        #   vibrund += ViR;  depth = vibrund>>8;  if depth>ViD: depth=ViD; vibrund-=ViR
        #   vibrunp += ViS;  val = VibTables[ViT][vibrunp] * depth >> 8         (vibrunp UBYTE)
        #   endfrq = MMulDiv(endfrq, LinearSlide{Up,Dn}Table[|val|], 65536)
        # The signed arithmetic >>8 makes the wobble ASYMMETRIC — for ViD=5 the sine peak
        # ±64 gives +64*5>>8=+1 (+6.25c) but −64*5>>8=−2 (−12.5c). My earlier smooth
        # 2^(semis/12) sine was symmetric ±8c and un-quantized — the "detuned" mismatch.
        if v.smp_idx and v.smp_idx <= len(self.samples):
            _avs = self.samples[v.smp_idx - 1]
            if getattr(_avs, 'vib_depth', 0) > 0:
                if getattr(v, '_av_trig', -1) != v.trigger_abs_tick:   # new note → restart
                    v._av_trig = v.trigger_abs_tick
                    v.autovib_runp = 0
                    v.autovib_rund = 0
                v.autovib_rund += _avs.vib_rate                       # sweep-in accumulator
                _depth = v.autovib_rund >> 8
                if _depth > _avs.vib_depth:
                    _depth = _avs.vib_depth
                    v.autovib_rund -= _avs.vib_rate                   # hold at ViD
                if _avs.vib_speed:
                    v.autovib_runp = (v.autovib_runp + _avs.vib_speed) & 0xFF
                    _vt = getattr(_avs, 'vib_type', 0) & 3
                    if _vt < 3:
                        _aval = VIB_TABLES[_vt][v.autovib_runp]
                    else:
                        import random
                        _aval = random.randint(-64, 64)
                    _aval = (_aval * _depth) >> 8                     # signed floor → asymmetric
                    _ef = int(v.frq)
                    if _aval < 0:
                        _ef = _muldiv(_ef, LINEAR_SLIDE_DN[-_aval], 65536)
                    elif _aval > 0:
                        _ef = _muldiv(_ef, LINEAR_SLIDE_UP[_aval], 65536)
                    freq_hz = float(_ef)
        # Sample position: approximate based on elapsed ticks
        dt_ticks = self.abs_tick - v.trigger_abs_tick
        ticks_per_sec = self.tempo * 2.0 / 5.0
        dt_sec = dt_ticks / ticks_per_sec
        if v.smp_idx and v.smp_idx <= len(self.samples):
            smp = self.samples[v.smp_idx - 1]
            samp_pos = int(v.trigger_samp_pos + dt_sec * freq_hz)
            # Apply looping for position estimate
            if smp.has_loop and smp.loop_end > smp.loop_start:
                span = smp.loop_end - smp.loop_start
                if samp_pos >= smp.loop_end and span > 0:
                    excess = samp_pos - smp.loop_start
                    samp_pos = smp.loop_start + (excess % span)
        else:
            samp_pos = 0
        # Filter state: use column's current filt_cutoff/filt_reson (Zxx + IFC/IFR)
        # col may be None for background NNA voices — use bypass defaults
        filt_cut = max(0, min(127, col.filt_cutoff if col is not None else 127))
        filt_res = max(0, min(127, col.filt_reson  if col is not None else 0))
        seg.tick_states.append((self.abs_tick, freq_hz, vol_f, pan_f, samp_pos,
                                filt_cut, filt_res))

    def _touch_voice(self, v: ITVoice):
        """Deactivate voice if it's become silent (MikIT ITVIRTCH::Touch).
        Called at start of tick, BEFORE column processing."""
        if not v.active:
            return
        if v.cut:
            v.cut = False
            v.active = False
            self._close_segment(v)
            return
        if v.nfc == 0 or v.sv == 0 or v.iv == 0:
            v.active = False
            self._close_segment(v)

    def _update_voice(self, v: ITVoice, col: ITColumn):
        """Update voice state (MikIT ITVIRTCH::Update).
        Called AFTER column processing each tick."""
        if v.kick and v.inst and v.smp_idx:
            v.reset_for_new_note(self.abs_tick)
            if v.smp_idx <= len(self.samples):
                v.sv = self.samples[v.smp_idx - 1].global_vol
            else:
                v.sv = 64
            v.iv = v.inst.global_vol
            v.nna = v.inst.nna
            v.kick = False
            self._start_segment(v, col)

        # Vol envelope
        v.update_vev()

        # Advance envelopes
        v.advance_envelopes()

        # Key-off → start fade
        if not v.keyon:
            vol_env = v.inst.vol_env if v.inst else None
            has_env = vol_env and vol_env.enabled and len(vol_env.points) >= 2
            if not has_env or (vol_env and vol_env.loop_enabled):
                v.dofade = True

        # Vol envelope done → fade (IT rule). XM/FT2 HOLDS the last envelope value until key-off
        # (libxmp + mikIT verified on letsgo.xm 2026-09-07: this rule killed every chip note at tick 6).
        if v.inst and v.inst.vol_env.enabled and not getattr(self, 'is_xm', False):
            if v.inst.vol_env.is_done(v.env_tick_vol, v.keyon):
                v.dofade = True

        # Fade
        if v.inst and v.dofade:
            fo = v.inst.fadeout
            if fo > 0:
                v.nfc = max(0, v.nfc - fo)

    def _process_tick(self):
        """Process one tick (MikIT MMODULE_IT::Update inner body)."""
        # 1. Touch: deactivate voices that died in the PREVIOUS tick
        for v in self.voices:
            self._touch_voice(v)

        # Process each column
        for ci in range(self.num_channels):
            col = self.columns[ci]
            col.own_vol = False
            col.own_frq = False
            col.own_ofs = False
            col.retrig = False
            col.tick = self.tick

            col.process_tick0(self.abs_tick)
            col.effects()

            if col.kick:
                if not col.retrig:
                    # Duplicate check
                    self._dup_check(col)
                    # NNA
                    if col.voice and col.voice.active:
                        self._do_nna(col)
                        new_v = self._find_or_steal_voice()
                    elif col.voice:
                        new_v = col.voice  # reuse inactive voice
                    else:
                        new_v = self._find_or_steal_voice()
                        if new_v is None:
                            new_v = self._alloc_voice()
                            self.voices.append(new_v)
                else:
                    new_v = col.voice

                if new_v:
                    # Close old segment if stealing
                    if new_v.vid in self._voice_segs and new_v.vid != (col.voice.vid if col.voice else -1):
                        self._close_segment(new_v)
                    # Clear stale pointer: old owner's col.voice still points here;
                    # when old col processes later this tick it overwrites our freq.
                    # Fix: clear it before reassigning so old col skips the update.
                    if 0 <= new_v.owner < len(self.columns) and new_v.owner != ci:
                        old_col = self.columns[new_v.owner]
                        if old_col.voice is new_v:
                            old_col.voice = None
                    new_v.owner = ci
                    new_v.active = True
                    new_v.keyon = True
                    new_v.dofade = False
                    new_v.background = False
                    new_v.cut = False
                    new_v.note = col.note
                    new_v.inst_idx = col.inst
                    new_v.smp_idx = col.smp
                    new_v.inst = self.instruments[col.inst - 1] if col.inst and col.inst <= len(self.instruments) else None
                    new_v.smp = self.samples[col.smp - 1] if col.smp and col.smp <= len(self.samples) else None
                    # Oxx sample offset: mikIT resets a past-end offset to 0 at
                    # voice start (mmod_it0.cpp:1157 `if(startoffset>=s->Length)
                    # startoffset=0;`) — match it exactly.
                    _so = col.start_offset if col.own_ofs else 0
                    if _so and new_v.smp is not None and _so >= new_v.smp.length:
                        _so = 0
                    new_v.start_offset = _so
                    new_v.kick = True
                    col.voice = new_v

                col.kick = False

            if col.voice:
                v = col.voice
                v.cv = col.cv
                v.np = col.np
                v.vol = col.ovol if col.own_vol else col.vol
                v.frq = col.ofrq if col.own_frq else col.frq
                if v.frq < 50:
                    v.frq = 50

            col.post_effects()

        if self.pattern_del_rq:
            self.pattern_delay = self.pattern_del_rq
            self.pattern_del_rq = 0

        # 3. Update all active voices (envelopes, fade)
        for v in self.voices:
            if v.active:
                col_ref = self.columns[v.owner] if 0 <= v.owner < len(self.columns) else None
                self._update_voice(v, col_ref)

        # 4. Snapshot all active voices AFTER update
        for v in self.voices:
            if v.active and v.vid in self._voice_seg_id:
                col_ref = self.columns[v.owner] if 0 <= v.owner < len(self.columns) else None
                self._snapshot_voice(v, col_ref)

    def _load_row(self, pat_idx, row_idx):
        """Load row data into column cells."""
        if pat_idx >= len(self.patterns):
            return
        pat = self.patterns[pat_idx]
        if row_idx >= len(pat):
            return
        row = pat[row_idx]
        for ci in range(min(self.num_channels, len(row))):
            self.columns[ci].cell = row[ci]

    def run(self, max_ticks=None) -> List[VoiceSegment]:
        """
        Simulate the song and return all voice segments.
        max_ticks: safety limit (default = 30 minutes at 60 ticks/sec).
        """
        if max_ticks is None:
            max_ticks = 30 * 60 * 60  # 30 min @ 60 ticks/sec

        # Init state
        self.speed = self.initial_speed
        self.tempo = self.initial_tempo
        self.run_gv = self.global_volume
        self.tick = self.speed  # force row load on first Update
        self.row = -1
        self.abs_tick = 0
        self.song_pos = 0
        self.order_jump = 0
        self.break_to_row = 0
        self.loop_to_row = 0    # SBx: row + 1 in the CURRENT pattern (v2.1)
        self.pattern_delay = 0
        self.pattern_del_rq = 0

        # Init voices pool
        self.voices = [self._alloc_voice() for _ in range(self.MAX_VOICES)]
        for v in self.voices:
            v.active = False
            v.background = True

        # Init columns
        self.columns = []
        for ci in range(self.num_channels):
            col = ITColumn(ci, self)
            col.cp = self.channel_pan[ci] if ci < len(self.channel_pan) else 32
            col.np = col.cp
            col.cv = self.channel_vol[ci] if ci < len(self.channel_vol) else 64
            self.columns.append(col)

        # Clear segments
        self._voice_segs = {}
        self._voice_seg_id = {}
        self._finished_segs = []
        # Per-tick tempo (BPM) — lets the segment-player baker map abs_tick →
        # wall-clock seconds for songs with mid-song tempo (Txx) changes.
        self._tick_tempos = []

        # Find first valid order
        self.song_pos = 0
        while self.song_pos < len(self.orders) and self.orders[self.song_pos] >= 0xFE:
            self.song_pos += 1
        if self.song_pos >= len(self.orders):
            return []

        pat_no = self.orders[self.song_pos]
        if pat_no >= len(self.patterns):
            return []
        current_pat_rows = len(self.patterns[pat_no])

        songs_done = False
        while self.abs_tick < max_ticks and not songs_done:
            # Advance tick counter
            self.tick += 1
            if self.tick >= self.speed:
                self.tick = 0

                if self.pattern_delay:
                    self.pattern_delay -= 1
                    if self.pattern_delay == 0:
                        self.row += 1
                else:
                    self.row += 1

                # SBx pattern loop: back to its row in the SAME pattern; a jump / break on the row wins (v2.1, user 12-20 "Fix them here")
                if self.loop_to_row and not (self.order_jump or self.break_to_row):
                    self.row = self.loop_to_row - 1
                self.loop_to_row = 0
                # Handle pattern boundary / order jump / break
                if self.row >= current_pat_rows or self.order_jump or self.break_to_row:
                    if self.order_jump:
                        self.song_pos = (self.order_jump - 1) % len(self.orders)
                        self.order_jump = 0
                        if self.song_pos == 0:
                            songs_done = True
                            break
                    else:
                        self.song_pos += 1

                    # Skip marker orders (254=skip, 255=end-of-subsong → continue to next)
                    while (self.song_pos < len(self.orders)
                           and self.orders[self.song_pos] in (0xFE, 0xFF)):
                        self.song_pos += 1

                    if self.song_pos >= len(self.orders):
                        songs_done = True
                        break

                    pat_no = self.orders[self.song_pos]
                    if pat_no >= len(self.patterns):
                        songs_done = True
                        break

                    if self.break_to_row:
                        self.row = max(0, self.break_to_row - 1)
                        self.break_to_row = 0
                    else:
                        self.row = 0

                    current_pat_rows = len(self.patterns[pat_no])
                    for _lc in self.columns:   # a new pattern: SBx loops start at its row 0 again (v2.1)
                        _lc.loopback_point = 0
                        _lc.loopback_count = 0

                # Load row data into columns
                self._load_row(pat_no, self.row)

            self._process_tick()
            self._tick_tempos.append(self.tempo)   # tempo active during this tick
            self.abs_tick += 1

        # Close any still-open segments (keyed by voice id in _voice_seg_id; _voice_segs is keyed by
        # segment id, so testing it here dropped every note still sounding at the song end)
        for v in self.voices:
            if v.vid in self._voice_seg_id:
                self._close_segment(v)

        return self._finished_segs

# ──────────────────────────────────────────────────────────────────────────────
# IT file loader (native, not through existing mod_player conversion)
# ──────────────────────────────────────────────────────────────────────────────

def load_it_native(filename: str) -> ITPlayer:
    """Parse an .it file and return a configured ITPlayer ready to run()."""
    with open(filename, 'rb') as f:
        blob = f.read()

    if blob[:4] != b'IMPM':
        raise ValueError("Not an IT file")

    player = ITPlayer()

    # SONG NAME (IT header bytes 4..29, NUL-padded). Was never read, so every
    # IT rendered as "UNTITLED" in the player's header even though the field
    # was populated — including SymMOD conversions, which carry the name over.
    player.title = blob[4:30].split(b'\x00')[0].decode('latin-1', 'ignore').strip()

    # Header
    ord_num = struct.unpack_from('<H', blob, 32)[0]
    ins_num = struct.unpack_from('<H', blob, 34)[0]
    smp_num = struct.unpack_from('<H', blob, 36)[0]
    pat_num = struct.unpack_from('<H', blob, 38)[0]
    cmwt    = struct.unpack_from('<H', blob, 42)[0]
    flags   = struct.unpack_from('<H', blob, 44)[0]
    player.linear_freq = bool(flags & 8)
    player.initial_speed = max(1, blob[50])
    player.initial_tempo = max(32, blob[51])
    player.global_volume = blob[48]
    player.mix_volume    = blob[49]

    chn_pan = blob[64:128]
    chn_vol = blob[128:192]

    cur = 192
    orders = list(blob[cur:cur+ord_num]); cur += ord_num
    ins_offsets = list(struct.unpack_from(f'<{ins_num}I', blob, cur)); cur += 4*ins_num
    smp_offsets = list(struct.unpack_from(f'<{smp_num}I', blob, cur)); cur += 4*smp_num
    pat_offsets = list(struct.unpack_from(f'<{pat_num}I', blob, cur)); cur += 4*pat_num

    player.orders = [b for b in orders if b != 0xFE or True]  # keep 0xFF end marker
    player.orders = orders  # raw including 0xFE skip and 0xFF end

    # Channel config
    def _count_chans():
        mx = 0
        lm = [0]*64
        for po in pat_offsets:
            if not po or po+8 > len(blob): continue
            length = struct.unpack_from('<H', blob, po)[0]
            data = blob[po+8:po+8+length]
            for i in range(64): lm[i] = 0
            n = len(data); c = 0
            while c < n:
                cv = data[c]; c += 1
                if cv == 0: continue
                ch = (cv-1) & 0x3F
                if ch+1 > mx: mx = ch+1
                if cv & 0x80:
                    if c >= n: break
                    mask = data[c]; c += 1; lm[ch] = mask
                else:
                    mask = lm[ch]
                if mask & 0x01: c += 1
                if mask & 0x02: c += 1
                if mask & 0x04: c += 1
                if mask & 0x08: c += 2
        return mx
    try:
        highest = _count_chans()
    except Exception:
        highest = 0
        for i in range(64):
            if (chn_pan[i] & 0x80) == 0: highest = i+1
    player.num_channels = max(4, min(64, highest)) if highest else 4

    player.channel_pan = []
    player.channel_vol = []
    for i in range(player.num_channels):
        p = chn_pan[i] & 0x7F if i < 64 else 32
        player.channel_pan.append(p)
        v = chn_vol[i] if i < 64 else 64
        player.channel_vol.append(v)

    # Load instruments
    player.instruments = []
    if cmwt >= 0x200:
        for off in ins_offsets:
            if not off or off+64 > len(blob) or blob[off:off+4] != b'IMPI':
                player.instruments.append(ITInstrument())
                continue
            inst = ITInstrument()
            inst.name = blob[off+32:off+58].rstrip(b'\x00').decode('latin-1', errors='ignore')
            inst.nna     = blob[off+17]
            inst.dct     = blob[off+18]
            inst.dca     = blob[off+19]
            inst.fadeout = struct.unpack_from('<H', blob, off+20)[0]
            inst.global_vol = blob[off+24] if off+24 < len(blob) else 128
            inst.dfp = blob[off+25] if off+25 < len(blob) else 0
            inst.pps = struct.unpack_from('<b', blob, off+22)[0] if off+22 < len(blob) else 0   # PPS @0x16 (was off+26=RV → 97% pans clamped full-right)
            inst.ppc = blob[off+23] if off+23 < len(blob) else 60                                # PPC @0x17 (was off+27=RP)
            # IFC/IFR: instrument initial filter cutoff/resonance (IT spec +58/+59)
            # Bit7=1 means the value is active; bit6-0 is the value (0-127).
            # IFC 127 (0x7F) = bypass; IFR 0 = no resonance.
            _ifc_b = blob[off+58] if off+58 < len(blob) else 0xFF
            _ifr_b = blob[off+59] if off+59 < len(blob) else 0x00
            inst.ifc = (_ifc_b & 0x7F) if (_ifc_b & 0x80) else 127   # 127=bypass
            inst.ifr = (_ifr_b & 0x7F) if (_ifr_b & 0x80) else 0
            # Note→sample map (120 entries at +64)
            n2s = [blob[off+64+n*2+1] for n in range(120)]
            n2n = [blob[off+64+n*2+0] for n in range(120)]
            inst.note_to_sample = n2s
            inst.note_to_note   = n2n
            # Volume envelope at +304
            for env_attr, env_base in [('vol_env', off+304), ('pan_env', off+386), ('ptc_env', off+468)]:
                if env_base + 82 > len(blob): continue
                flg = blob[env_base]
                num = blob[env_base+1]
                env = ITEnvelope()
                env.enabled        = bool(flg & 0x01) and num > 0
                env.loop_enabled   = bool(flg & 0x02)
                env.sustain_enabled= bool(flg & 0x04)
                env.loop_start     = blob[env_base+2]
                env.loop_end       = blob[env_base+3]
                env.sus_start      = blob[env_base+4]
                env.sus_end        = blob[env_base+5]
                if env.enabled:
                    for p in range(min(num, 25)):
                        v = blob[env_base+6+p*3]
                        t = struct.unpack_from('<H', blob, env_base+6+p*3+1)[0]
                        env.points.append(ITEnvPoint(t, v))
                setattr(inst, env_attr, env)
            player.instruments.append(inst)
    else:
        # Old format / sample mode: create identity instruments
        for i in range(smp_num):
            inst = ITInstrument()
            inst.note_to_sample = [i+1]*120
            inst.note_to_note   = list(range(120))
            player.instruments.append(inst)

    # If not using instruments mode, create identity mapping
    if not (flags & 0x04):  # IT_USE_INST bit
        player.instruments = []
        for i in range(smp_num):
            inst = ITInstrument()
            inst.note_to_sample = [i+1]*120
            inst.note_to_note   = list(range(120))
            player.instruments.append(inst)

    # Load samples (metadata only — PCM data managed by existing mod_player.py)
    import numpy as np
    player.samples = []
    for so in smp_offsets:
        if not so or so+80 > len(blob) or blob[so:so+4] != b'IMPS':
            player.samples.append(ITSample())
            continue
        s = ITSample()
        # IMPS layout: +4=dos filename(12), +16=0, +17=GvL, +18=Flg, +19=Vol,
        # +20=name(26), +46=Cvt, +47=DfP, +48=Length, +52=LoopBeg, +56=LoopEnd,
        # +60=C5Speed, +64=SusLoopBeg, +68=SusLoopEnd, +72=SmpOffset, +76=ViS..ViT
        s.global_vol = blob[so+17] if so+17 < len(blob) else 64   # GvL 0..64
        flags_s      = blob[so+18]
        s.vol        = blob[so+19]                                  # Vol 0..64
        s.name       = blob[so+20:so+46].rstrip(b'\x00').decode('latin-1', errors='ignore')
        cvt          = blob[so+46]
        s.dfp        = blob[so+47] if so+47 < len(blob) else 0
        s.length     = struct.unpack_from('<I', blob, so+48)[0]
        s.loop_start = struct.unpack_from('<I', blob, so+52)[0]
        s.loop_end   = struct.unpack_from('<I', blob, so+56)[0]
        s.c5speed    = struct.unpack_from('<I', blob, so+60)[0]
        s.sus_loop_start = struct.unpack_from('<I', blob, so+64)[0]
        s.sus_loop_end   = struct.unpack_from('<I', blob, so+68)[0]
        # IT sample flags (IMPS+0x12): bit4=loop, bit5=sustain-loop, bit6=ping-pong(bidi)
        # nna_replay.read_it_bidi confirms: bidi = (fl&0x10) AND (fl&0x40)
        # Old code used 0x08 for bidi — that's bit3 (ping-pong sustain), NOT ping-pong.
        # Fix: bidi_loop = bit6 (0x40), matching nna_replay.read_it_bidi exactly.
        s.has_loop    = bool(flags_s & 0x10)
        s.has_sus_loop= bool(flags_s & 0x20)
        s.bidi_loop   = bool(flags_s & 0x40)
        s.bidi_sus    = bool(flags_s & 0x20)
        s.vib_speed  = blob[so+76] if so+76 < len(blob) else 0
        s.vib_depth  = blob[so+77] if so+77 < len(blob) else 0
        s.vib_rate   = blob[so+78] if so+78 < len(blob) else 0
        s.vib_type   = blob[so+79] if so+79 < len(blob) else 0
        if not s.c5speed: s.c5speed = 8363
        player.samples.append(s)

    # Decode patterns (native IT cells, not MOD conversion)
    player.patterns = []
    for po in pat_offsets:
        if not po:
            player.patterns.append(_empty_it_pattern(64, player.num_channels))
            continue
        length   = struct.unpack_from('<H', blob, po)[0]
        num_rows = struct.unpack_from('<H', blob, po+2)[0]
        data = blob[po+8:po+8+length]
        player.patterns.append(_decode_it_pattern(data, num_rows, player.num_channels))

    return player


# ──────────────────────────────────────────────────────────────────────────────
# S3M loader
# ──────────────────────────────────────────────────────────────────────────────

# S3M note byte: high nibble = octave (0–7), low nibble = semitone (0–11).
# S3M/ST3's reference pitch (where c2spd/c5speed applies) is C-4 (oct=4,semi=0),
# NOT C-2; IT's reference is C-5 (note 60). Offset = 60 - (4*12+0) = 12, so
# IT_note = oct*12 + semi + 12.
# (Was 36 — a 2-octave-too-high port bug: it made every S3M note 24 semitones
# sharp vs the C++ MikIT oracle AND the GLSL pattern path. Latent until the
# segment player first used mikit's ABSOLUTE S3M frequency; pitch-RATIO audits
# and pan extraction are unaffected by a uniform note shift. Empirically: offset
# 12 matches the oracle centroid (ratio 1.07); 36 was 2.74x too bright.)
_S3M_NOTE_OFFSET = 12

def _s3m_note_to_it(note_byte):
    """Convert raw S3M note byte to IT note number (0-based, 0=C-0)."""
    if note_byte == 0xFF or note_byte == 0xFE:
        return 255 if note_byte == 0xFF else 254   # no-note / note-off
    oct_  = (note_byte >> 4) & 0x0F
    semi  = note_byte & 0x0F
    return max(0, min(119, oct_ * 12 + semi + _S3M_NOTE_OFFSET))

# S3M command numbers (1=A, 2=B, …) map 1:1 to IT effect numbers (eff=1 is A).
# Only special cases need adjustment; the mapping is almost fully transparent.
def _s3m_eff_to_it(cmd, param):
    """Return (it_eff, it_par) for an S3M (command, param) pair."""
    if cmd == 0:
        return 0, 0
    # S3M C (pattern break) stores the row in BCD; IT C uses plain binary.
    if cmd == 3:
        par = ((param >> 4) * 10) + (param & 0xF)
        return 3, min(par, 63)
    # S3M A (set speed) and T (set tempo) are separate commands; IT uses the
    # same numbering so pass through as-is (A=eff1 speed, T=eff20 tempo).
    return cmd, param


def load_s3m_native(filename: str) -> 'ITPlayer':
    """Parse an S3M file and return an ITPlayer ready to run()."""
    with open(filename, 'rb') as f:
        blob = f.read()

    if len(blob) < 96 or blob[28] != 0x1A or blob[44:48] != b'SCRM':
        raise ValueError("Not an S3M file")

    player = ITPlayer()
    player.linear_freq = False   # S3M uses Amiga-style log slides

    title = blob[0:28].rstrip(b'\x00').decode('latin-1', errors='ignore')

    ord_num  = struct.unpack_from('<H', blob, 32)[0]
    ins_num  = struct.unpack_from('<H', blob, 34)[0]
    pat_num  = struct.unpack_from('<H', blob, 36)[0]

    player.global_volume = blob[48]
    player.initial_speed = max(1, blob[49])
    player.initial_tempo = max(32, blob[50])
    player.run_gv        = player.global_volume

    ffi = blob[0x2A]
    samples_unsigned = (ffi != 1)

    channel_settings = list(blob[64:96])

    # Count active channels and build pan map
    active_chans = []
    for i, cs in enumerate(channel_settings):
        if cs < 16:
            active_chans.append(i)
    player.num_channels = max(4, len(active_chans))

    # S3M channel pan: bits 3-0 of channel_settings encode L/R.
    # Values 0-7 = left channels, 8-15 = right channels, ≥16 = disabled.
    # Master-volume bit7 (offset 0x33) is ST3's stereo flag: when it is CLEAR
    # the song is MONO — ST3 mixes every channel to centre and ignores the L/R
    # channel assignment. Honouring it fixes hard-panned mono-flagged files
    # (e.g. ascent.s3m / introspect.s3m, which otherwise throw every instrument
    # fully into one ear). Stereo-flagged files (2ND_PM, pod, skyscraper, …)
    # keep their existing hard L/R derivation. S8x effects still override below.
    s3m_stereo = bool(blob[0x33] & 0x80)
    player.s3m_mono = not s3m_stereo   # mono master → force every voice to centre (incl. S8x)
    player.channel_pan = []
    player.channel_vol = []
    for i in range(player.num_channels):
        cs = channel_settings[i] if i < 32 else 0x08
        if not s3m_stereo:   # mono master → centre (ST3 mono playback)
            player.channel_pan.append(32)
        elif cs < 8:    # left  — ST3 reference default 0x3 of 0xF ("left dominant"), ≈13/64, NOT hard 0
            player.channel_pan.append(13)
        elif cs < 16:   # right — ST3 reference default 0xC of 0xF ("right dominant"), ≈51/64, NOT hard 64
            player.channel_pan.append(51)
        else:
            player.channel_pan.append(32)
        player.channel_vol.append(64)

    # Orders
    cur = 96
    orders_raw = list(blob[cur:cur+ord_num]); cur += ord_num
    player.orders = [o for o in orders_raw if o < 254]  # drop skip(254)/end(255)

    ins_paras = list(struct.unpack_from(f'<{ins_num}H', blob, cur)); cur += 2*ins_num
    pat_paras = list(struct.unpack_from(f'<{pat_num}H', blob, cur)); cur += 2*pat_num

    # Load samples → ITSample + identity ITInstrument
    import numpy as np
    player.samples     = []
    player.instruments = []
    for i, para in enumerate(ins_paras):
        smp  = ITSample()
        inst = ITInstrument()
        inst.note_to_sample = [i+1]*120
        inst.note_to_note   = list(range(120))

        if para:
            off = para * 16
            if off + 80 <= len(blob) and blob[off] == 1:  # type 1 = PCM sample
                memseg_hi = blob[off+13]
                memseg    = struct.unpack_from('<H', blob, off+14)[0]
                samp_off  = ((memseg_hi << 16) | memseg) * 16
                smp.length     = struct.unpack_from('<I', blob, off+16)[0]
                loop_beg       = struct.unpack_from('<I', blob, off+20)[0]
                loop_end       = struct.unpack_from('<I', blob, off+24)[0]
                smp.vol        = blob[off+28]
                smp.global_vol = 64
                flags          = blob[off+31]
                c2spd          = struct.unpack_from('<I', blob, off+32)[0]
                smp.c5speed    = c2spd if c2spd else 8363
                smp.name       = blob[off+48:off+76].rstrip(b'\x00').decode('latin-1', errors='ignore')
                if flags & 1:
                    smp.has_loop   = True
                    smp.loop_start = loop_beg
                    smp.loop_end   = loop_end
                if flags & 4:
                    smp.bidi_loop  = True
        player.samples.append(smp)
        player.instruments.append(inst)

    # Decode patterns
    player.patterns = []
    for para in pat_paras:
        if not para:
            player.patterns.append(_empty_it_pattern(64, player.num_channels))
            continue
        off = para * 16
        if off + 2 > len(blob):
            player.patterns.append(_empty_it_pattern(64, player.num_channels))
            continue
        plen = struct.unpack_from('<H', blob, off)[0]
        data = blob[off+2 : off+2+plen]
        player.patterns.append(_decode_s3m_pattern(data, 64, player.num_channels))

    return player


def _decode_s3m_pattern(data, num_rows, num_chans):
    """Decode S3M packed pattern into list[row][ch] of ITCell."""
    rows = _empty_it_pattern(num_rows, num_chans)
    pos = 0; row = 0
    n = len(data)
    while row < num_rows and pos < n:
        what = data[pos]; pos += 1
        if what == 0:
            row += 1
            continue
        ch = what & 31
        cell = ITCell()
        if what & 32:  # note + instrument
            if pos + 1 >= n: break
            nb   = data[pos]; pos += 1
            inst = data[pos]; pos += 1
            if nb < 0xF0:   # real note
                cell.note     = _s3m_note_to_it(nb)
                cell.has_note = True
            elif nb == 0xFE:
                cell.note = 254; cell.has_note = True   # note-cut
            elif nb == 0xFF:
                pass                                     # no note
            if inst:
                cell.inst = inst; cell.has_inst = True
        if what & 64:  # volume
            if pos >= n: break
            vol = data[pos]; pos += 1
            if vol <= 64:
                cell.vol = vol; cell.has_vol = True
        if what & 128:  # effect
            if pos + 1 >= n: break
            cmd  = data[pos]; pos += 1
            par  = data[pos]; pos += 1
            eff, epar = _s3m_eff_to_it(cmd, par)
            if eff:
                cell.eff = eff; cell.par = epar; cell.has_eff = True
        if ch < num_chans:
            rows[row][ch] = cell
    return rows


# ──────────────────────────────────────────────────────────────────────────────
# MOD loader
# ──────────────────────────────────────────────────────────────────────────────

# ProTracker period table (C-0 .. B-3), no finetune.  Index = note 0..47.
# In MOD, C-2 (index 24) = "natural" pitch, mapping to IT C-5 (note 60).
# Offset = 60 - 24 = 36.
_MOD_AMIGA_PERIODS = [
    1712,1616,1525,1440,1357,1281,1209,1141,1077,1017, 961, 907,
     856, 808, 763, 720, 678, 640, 604, 570, 538, 508, 480, 453,
     428, 404, 381, 360, 339, 320, 302, 285, 269, 254, 240, 226,
     214, 202, 190, 180, 170, 160, 151, 143, 135, 127, 120, 113,
]
_MOD_NOTE_OFFSET = 36   # IT_note = MOD_period_index + 36

# c4speeds[finetune] — effective C-5 playback rate per finetune nibble.
_MOD_C4SPEEDS = [8363,8413,8463,8529,8581,8651,8723,8757,
                 7895,7941,7985,8046,8107,8169,8232,8280]

def _mod_period_to_it_note(period: int, finetune: int) -> int:
    """Convert a raw MOD period to an IT note number (0-based).
    Finds the closest entry in the finetune-adjusted period table."""
    if period <= 0:
        return 0
    ft = finetune & 0xF
    c5 = _MOD_C4SPEEDS[ft]
    # period_for_note = _MOD_AMIGA_PERIODS[i] * 8363 / c5
    best_note = 0; best_err = 1 << 30
    for i, p0 in enumerate(_MOD_AMIGA_PERIODS):
        adj = int(p0 * 8363 / c5)
        err = abs(adj - period)
        if err < best_err:
            best_err = err; best_note = i
    return best_note + _MOD_NOTE_OFFSET   # → IT note 36..83

def _mod_eff_to_it(eff, par):
    """Convert MOD (eff_nibble, param) to (it_eff, it_par).
    Returns (0, 0) if no IT equivalent."""
    if eff == 0x0:
        return (10, par) if par else (0, 0)   # J Arpeggio (skip if par==0)
    elif eff == 0x1: return (6,  par)          # F Porta up
    elif eff == 0x2: return (5,  par)          # E Porta down
    elif eff == 0x3: return (7,  par)          # G Tone porta
    elif eff == 0x4: return (8,  par)          # H Vibrato
    elif eff == 0x5: return (12, par)          # L Tone porta + vol slide
    elif eff == 0x6: return (11, par)          # K Vibrato + vol slide
    elif eff == 0x7: return (18, par)          # R Tremolo
    elif eff == 0x8:                           # Set pan → X (0-255 → 0-64)
        return (24, max(0, min(64, par >> 2)))
    elif eff == 0x9: return (15, par)          # O Sample offset
    elif eff == 0xA: return (4,  par)          # D Vol slide
    elif eff == 0xB: return (2,  par)          # B Jump to order
    elif eff == 0xC: return (0,  0)            # Set vol — handled as vol column
    elif eff == 0xD:                           # Pattern break (BCD in MOD)
        row = ((par >> 4) * 10) + (par & 0xF)
        return (3, min(row, 63))
    elif eff == 0xE:                           # Extended effects
        sub = (par >> 4) & 0xF
        val = par & 0xF
        if sub == 0x1: return (6,  0xF0 | val)   # Fine porta up
        elif sub == 0x2: return (5,  0xF0 | val)  # Fine porta down
        elif sub == 0x9: return (17, 0x00 | val)  # Retrig (Q0x)
        elif sub == 0xA: return (4,  0xF0 | val)  # Fine vol up
        elif sub == 0xB: return (4,  (val << 4) | 0xF)  # Fine vol down
        elif sub == 0xC: return (19, 0xC0 | val)  # S Cut note (SCx)
        elif sub == 0xD: return (19, 0xD0 | val)  # S Note delay (SDx)
        elif sub == 0x6: return (19, 0x60 | val)  # S Pattern loop (S6x)
        return (0, 0)
    elif eff == 0xF:
        if par == 0:   return (0,  0)
        elif par < 32: return (1,  par)   # A Set speed
        else:          return (20, par)   # T Set tempo
    return (0, 0)


def load_mod_native(filename: str) -> 'ITPlayer':
    """Parse a MOD file and return an ITPlayer ready to run()."""
    with open(filename, 'rb') as f:
        blob = f.read()

    if len(blob) < 1084:
        raise ValueError("File too short for MOD")

    player = ITPlayer()
    player.linear_freq = False   # MOD uses Amiga log slides

    # Determine channel count from signature at offset 1080
    sig = blob[1080:1084]
    if sig in (b'M.K.', b'M!K!', b'M&K!', b'N.T.', b'FLT4', b'4CHN'):
        num_ch = 4
    elif sig in (b'FLT8', b'OCTA', b'CD81', b'OKTA'):
        num_ch = 8
    elif sig[1:4] == b'CHN' and sig[0:1].isdigit():
        num_ch = int(sig[0:1])
    elif sig[2:4] in (b'CH', b'CN') and sig[0:2].isdigit():
        num_ch = int(sig[0:2])
    elif sig[:3] == b'TDZ' and sig[3:4].isdigit():
        num_ch = int(sig[3:4])
    else:
        num_ch = 4
    player.num_channels = num_ch

    # MOD 4-channel pan layout — SOFT 25%/75%, order = the C++ mikIT oracle as
    # MEASURED (2026-08-15, cannon hip-hop MIKIT_TICKLOG: ch0..3 pans
    # 191,64,191,64 = R,L,R,L ALTERNATING — the old LRRL reading of
    # mmod_mod.cpp's formula was wrong; the log is ground truth). VLC's field
    # matches this order too (side/mid 0.50 vs C++ 0.51; the LRRL table put
    # ch1+ch2 on the SAME side → doubled parts stacked → side/mid 0.32, the
    # user's "VLC more engulfing"). Stays SOFT (not hard flush [0,64,64,0] —
    # that was the "first pattern comes out one ear" bake). Cycles %4 for
    # 8ch/16ch MODs: RLRL RLRL …
    _pan4 = [48, 16, 48, 16]
    player.channel_pan = [_pan4[i % 4] for i in range(num_ch)]
    player.channel_vol = [64] * num_ch

    # Read 31-sample headers
    import numpy as np
    samples_meta = []
    cur = 20
    for i in range(31):
        sname  = blob[cur:cur+22].rstrip(b'\x00').decode('latin-1', errors='ignore')
        slen   = struct.unpack_from('>H', blob, cur+22)[0] * 2
        ft_raw = blob[cur+24] & 0x0F
        finetune = ft_raw if ft_raw <= 7 else ft_raw - 16
        vol    = blob[cur+25]
        rpt    = struct.unpack_from('>H', blob, cur+26)[0] * 2
        rlen   = struct.unpack_from('>H', blob, cur+28)[0] * 2
        if rlen <= 2: rlen = 0
        samples_meta.append({'name': sname, 'length': slen, 'finetune': ft_raw,
                              'volume': vol, 'repeat_point': rpt, 'repeat_length': rlen})
        cur += 30

    song_length = blob[cur]; cur += 1
    cur += 1   # restart byte
    orders_raw = list(blob[cur:cur+128]); cur += 128
    player.orders = orders_raw[:song_length]
    num_patterns = max(player.orders) + 1

    cur += 4   # skip signature

    # Build patterns
    player.patterns = []
    for _ in range(num_patterns):
        rows = _empty_it_pattern(64, num_ch)
        for row in range(64):
            for ch in range(num_ch):
                if cur + 4 > len(blob): break
                word = struct.unpack_from('>I', blob, cur)[0]; cur += 4
                snum   = ((word >> 24) & 0xF0) | ((word >> 12) & 0x0F)
                period = (word >> 16) & 0x0FFF
                eff    = (word >> 8)  & 0x0F
                par    = word & 0xFF

                cell = ITCell()
                if period:
                    # Determine note from period against the BASE (finetune-0)
                    # table. MOD pattern periods are base-table values; the
                    # sample's finetune is carried by c5speed at playback.
                    # Quantizing against the finetune-ADJUSTED table shifted
                    # the reference by up to 58.6 cents (ft +5), flipping the
                    # nearest note ONE SEMITONE DOWN for |ft| >= 4 — every
                    # note on a +5 sample played 103 cents flat vs C++ MikIT
                    # (reassurance-1.mod ch0, 8736/8736 ticks off).
                    it_note = _mod_period_to_it_note(period, 0)
                    cell.note = it_note; cell.has_note = True
                if snum:
                    cell.inst = snum; cell.has_inst = True
                if eff == 0xC:   # Set volume → volume column
                    cell.vol = min(64, par); cell.has_vol = True
                else:
                    it_eff, it_par = _mod_eff_to_it(eff, par)
                    if it_eff:
                        cell.eff = it_eff; cell.par = it_par; cell.has_eff = True
                rows[row][ch] = cell
        player.patterns.append(rows)

    # Scan first pattern for initial speed/tempo (MOD Fxx in row 0)
    player.initial_speed = 6
    player.initial_tempo = 125
    if player.orders and num_patterns > 0:
        p0 = player.patterns[player.orders[0]]
        for row in p0[:8]:
            for cell in row:
                if cell.has_eff and cell.eff == 1 and cell.par:   # A = speed
                    player.initial_speed = cell.par
                elif cell.has_eff and cell.eff == 20 and cell.par: # T = tempo
                    player.initial_tempo = cell.par

    # Load sample PCM data and build ITSample + identity ITInstrument
    player.samples     = []
    player.instruments = []
    for i, sm in enumerate(samples_meta):
        smp  = ITSample()
        inst = ITInstrument()
        inst.note_to_sample = [i+1]*120
        inst.note_to_note   = list(range(120))
        smp.c5speed    = _MOD_C4SPEEDS[sm['finetune'] & 0xF]
        smp.vol        = sm['volume']
        smp.global_vol = 64
        smp.name       = sm['name']
        smp.length     = sm['length']
        if sm['repeat_length'] > 0:
            smp.has_loop   = True
            smp.loop_start = sm['repeat_point']
            smp.loop_end   = sm['repeat_point'] + sm['repeat_length']
        if sm['length'] > 0 and cur + sm['length'] <= len(blob):
            cur += sm['length']   # skip raw PCM (not used by mikit_engine)
        player.samples.append(smp)
        player.instruments.append(inst)

    return player


def _empty_it_pattern(num_rows, num_chans):
    return [[ITCell() for _ in range(num_chans)] for _ in range(num_rows)]


def _decode_it_pattern(data, num_rows, num_chans):
    """Decode IT compressed pattern into list[row][ch] of ITCell."""
    rows = _empty_it_pattern(num_rows, num_chans)
    last_mask = [0]*64
    last_note = [0]*64
    last_inst = [0]*64
    last_vol  = [0xFF]*64
    last_eff  = [0]*64
    last_par  = [0]*64
    # IT effect memory
    last_D = [0]*64; last_E = [0]*64; last_F = [0]*64; last_G = [0]*64
    n = len(data); cur = 0; row = 0
    while row < num_rows and cur < n:
        chvar = data[cur]; cur += 1
        if chvar == 0:
            row += 1
            continue
        ch = (chvar - 1) & 0x3F
        if chvar & 0x80:
            if cur >= n: break
            mask = data[cur]; cur += 1
            last_mask[ch] = mask
        else:
            mask = last_mask[ch]
        note = inst = vol = eff = par = 0
        has_note = has_inst = has_vol = has_eff = False
        if mask & 0x01:
            note = data[cur]; cur += 1
            last_note[ch] = note
            has_note = True
        if mask & 0x02:
            inst = data[cur]; cur += 1
            last_inst[ch] = inst
            has_inst = True
        if mask & 0x04:
            vol = data[cur]; cur += 1
            last_vol[ch] = vol
            has_vol = True
        if mask & 0x08:
            eff = data[cur]; par = data[cur+1]; cur += 2
            last_eff[ch] = eff; last_par[ch] = par
            has_eff = True
        if mask & 0x10:
            note = last_note[ch]; has_note = True
        if mask & 0x20:
            inst = last_inst[ch]
            # Don't set has_inst for inherited — no envelope/vol reset
        if mask & 0x40:
            vol = last_vol[ch]; has_vol = True
        if mask & 0x80:
            eff = last_eff[ch]; par = last_par[ch]; has_eff = True

        if ch >= num_chans:
            continue

        # IT effect memory (D/E/F/G with par=0 → reuse last)
        if has_eff:
            if eff == 4 and par == 0 and last_D[ch]: par = last_D[ch]
            elif eff == 5 and par == 0 and last_E[ch]: par = last_E[ch]
            elif eff == 6 and par == 0 and last_F[ch]: par = last_F[ch]
            elif eff == 7 and par == 0 and last_G[ch]: par = last_G[ch]
            if par:
                if eff == 4: last_D[ch] = par
                elif eff == 5: last_E[ch] = par
                elif eff == 6: last_F[ch] = par
                elif eff == 7: last_G[ch] = par
            # Xxx is 00-FF in an IT file (X80 = centre); the engine pans 0-64, as load_mod_native's 8xx >> 2
            # (v2.1, user 12-20 "Fix them here": X40 and up played hard right)
            if eff == 24:
                par = min(64, (par + 2) >> 2)

        cell = ITCell(
            note=note, inst=inst, vol=vol, eff=eff, par=par,
            has_note=has_note, has_inst=has_inst, has_vol=has_vol, has_eff=has_eff,
        )
        rows[row][ch] = cell

    return rows


# ──────────────────────────────────────────────────────────────────────────────
# Timeline → GLSL encoder
# ──────────────────────────────────────────────────────────────────────────────

def encode_timeline_glsl(segments: List[VoiceSegment], ticks_per_sec: float) -> dict:
    """
    Convert voice segments to compact GLSL-ready arrays.

    Returns a dict with keys:
        num_segs         int
        seg_start_tick   list[int]
        seg_end_tick     list[int]
        seg_sample       list[int]   (0-based)
        seg_loop_start   list[int]
        seg_loop_end     list[int]
        seg_loop_type    list[int]
        seg_freq         list[float] per segment start freq in Hz
        seg_vol          list[float] per segment start vol 0-1
        seg_pan          list[float] per segment start pan 0-1
        seg_samp_pos     list[int]   sample position at start_tick
        seg_freq_mul     list[float] per-tick freq multiplier (1.0 = constant)
        seg_vol_delta    list[float] per-tick vol delta (0.0 = constant)
    """
    out = {
        'num_segs': 0,
        'seg_start_tick': [], 'seg_end_tick': [],
        'seg_sample': [],
        'seg_loop_start': [], 'seg_loop_end': [], 'seg_loop_type': [],
        'seg_freq': [], 'seg_vol': [], 'seg_pan': [],
        'seg_samp_pos': [],
        'seg_freq_mul': [], 'seg_vol_delta': [],
    }

    for seg in segments:
        if not seg.tick_states:
            continue
        # Use first state as base
        t0, f0, v0, p0, pos0 = seg.tick_states[0]

        # Compute per-tick freq multiplier and vol delta by linear regression
        freq_mul = 1.0
        vol_delta = 0.0
        if len(seg.tick_states) > 1:
            t_last, f_last, v_last, p_last, pos_last = seg.tick_states[-1]
            dt = t_last - t0
            if dt > 0 and f0 > 0:
                freq_mul = (f_last / f0) ** (1.0 / dt)
            if dt > 0:
                vol_delta = (v_last - v0) / dt

        end_tick = seg.end_tick if seg.end_tick >= 0 else (
            seg.tick_states[-1][0] + 1 if seg.tick_states else seg.start_tick + 1
        )

        out['seg_start_tick'].append(seg.start_tick)
        out['seg_end_tick'].append(end_tick)
        out['seg_sample'].append(seg.sample_idx)
        out['seg_loop_start'].append(seg.loop_start)
        out['seg_loop_end'].append(seg.loop_end)
        out['seg_loop_type'].append(seg.loop_type)
        out['seg_freq'].append(f0)
        out['seg_vol'].append(v0)
        out['seg_pan'].append(p0)
        out['seg_samp_pos'].append(pos0)
        out['seg_freq_mul'].append(freq_mul)
        out['seg_vol_delta'].append(vol_delta)

    out['num_segs'] = len(out['seg_start_tick'])
    return out


def timeline_to_glsl_arrays(tl: dict, ticks_per_sec: float) -> str:
    """
    Emit GLSL const array declarations from a timeline dict.
    Returns a GLSL string fragment to inject into the Common tab.
    """
    n = tl['num_segs']
    if n == 0:
        return "// timeline: no segments\nconst int TL_NUM_SEGS = 0;\n"

    def _ints(arr, name):
        vals = ', '.join(str(int(x)) for x in arr)
        return f"const int {name}[{n}] = int[]({vals});\n"

    def _floats(arr, name, scale=1.0):
        vals = ', '.join(f"{float(x)*scale:.6f}" for x in arr)
        return f"const float {name}[{n}] = float[]({vals});\n"

    lines = [f"const int TL_NUM_SEGS = {n};\n"]
    lines.append(f"const float TL_TICKS_PER_SEC = {ticks_per_sec:.4f};\n")
    lines.append(_ints(tl['seg_start_tick'],  'tlSegStart'))
    lines.append(_ints(tl['seg_end_tick'],    'tlSegEnd'))
    lines.append(_ints(tl['seg_sample'],      'tlSegSample'))
    lines.append(_ints(tl['seg_loop_start'],  'tlSegLoopSt'))
    lines.append(_ints(tl['seg_loop_end'],    'tlSegLoopEn'))
    lines.append(_ints(tl['seg_loop_type'],   'tlSegLoopTy'))
    lines.append(_floats(tl['seg_freq'],      'tlSegFreq'))
    lines.append(_floats(tl['seg_vol'],       'tlSegVol'))
    lines.append(_floats(tl['seg_pan'],       'tlSegPan'))
    lines.append(_ints(tl['seg_samp_pos'],    'tlSegPos'))
    lines.append(_floats(tl['seg_freq_mul'],  'tlSegFreqMul'))
    lines.append(_floats(tl['seg_vol_delta'], 'tlSegVolDelta'))
    return ''.join(lines)


# ──────────────────────────────────────────────────────────────────────────────
# GLSL Sound shader fragment for timeline playback
# ──────────────────────────────────────────────────────────────────────────────

GLSL_TIMELINE_SOUND = r"""
// ── Timeline-based channel output ─────────────────────────────────────────
// Replaces the old pattern-simulation getChannelOutput.
// At time T: find all active segments, sum their sample outputs.

float tlReadSample(int smpIdx, int pos) {
    // Delegates to the existing VQ sample reader from Common.
    return getSampleAt(smpIdx, pos);
}

vec2 tlGetOutput(float T) {
    vec2 out_lr = vec2(0.0);
    int tick_T = int(T * TL_TICKS_PER_SEC);

    for (int i = 0; i < TL_NUM_SEGS; i++) {
        if (tick_T < tlSegStart[i] || tick_T >= tlSegEnd[i])
            continue;

        float seg_start_sec = float(tlSegStart[i]) / TL_TICKS_PER_SEC;
        float dt = T - seg_start_sec;
        if (dt < 0.0) continue;

        // Reconstruct frequency at time T
        float freq = tlSegFreq[i] * pow(tlSegFreqMul[i],
            (T - seg_start_sec) * TL_TICKS_PER_SEC);

        // Reconstruct volume at time T
        float vol = clamp(tlSegVol[i] + tlSegVolDelta[i] *
            (T - seg_start_sec) * TL_TICKS_PER_SEC, 0.0, 1.0);

        float pan = tlSegPan[i];  // 0=L, 1=R

        // Compute sample position
        int samp_pos = tlSegPos[i] + int(dt * freq);

        // Apply looping
        int ls = tlSegLoopSt[i], le = tlSegLoopEn[i];
        int lt = tlSegLoopTy[i];
        if (lt > 0 && le > ls && samp_pos >= le) {
            int span = le - ls;
            samp_pos = ls + ((samp_pos - ls) % span);
        }

        float s = tlReadSample(tlSegSample[i], samp_pos);
        float panR = 0.25 + 0.5 * pan;
        out_lr += s * vol * vec2(1.0 - panR, panR);
    }
    return out_lr;
}
"""

# ──────────────────────────────────────────────────────────────────────────────
# Quick self-test
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    import sys
    if len(sys.argv) < 2:
        print("Usage: python mikit_engine.py <file.it>")
        sys.exit(1)
    p = load_it_native(sys.argv[1])
    print(f"Loaded: {len(p.instruments)} instruments, {len(p.samples)} samples, "
          f"{len(p.patterns)} patterns, {len(p.orders)} orders, "
          f"{p.num_channels} channels, speed={p.initial_speed} tempo={p.initial_tempo}")
    print("Simulating...")
    segs = p.run()
    print(f"Got {len(segs)} voice segments")
    tps = p.initial_tempo * 2.0 / 5.0
    tl = encode_timeline_glsl(segs, tps)
    print(f"Timeline: {tl['num_segs']} segments")
    total_dur = max((s.end_tick for s in segs if s.end_tick >= 0), default=0) / tps
    print(f"Song duration: {total_dur:.1f}s")
