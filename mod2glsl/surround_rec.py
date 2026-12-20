#!/usr/bin/env python3
"""surround_rec.py - the 7.1 / 5.1 tracks behind the page REC menu's "AAC 7.1" and "AAC 5.1" (mod2glsl player page).
Made 2026-12-14 for the user's "7.1 adts mp4 vid" / "it should be a popup menu at the bottom".

The page plays (and its stereo REC records) the Sound tab's stereo mix; the page has no 7.1 / 5.1 sound of its own.
So the build renders the song once more in 7.1 + 5.1 with surround51.py (Surrealizer's 8 VBAP lanes as the 7.1, the
5.1 folded from them: the same mixer and the same --s51-* switches as --mp3s51), encodes each layout with the page's
own FDK AAC encoder (fdkaacenc.wasm, run by node: surround_rec_enc.js) and writes it next to the page:
    PAGE_rec71.js   AAC-LC 7.1 (FDK MODE_7_1_REAR_SURROUND, a PCE: L R C LFE Lrear Rrear Ls Rs), 1120 kbps
    PAGE_rec51.js   AAC-LC 5.1 (L R C LFE Ls Rs), 800 kbps
(160 kbps per full-range channel, as the stereo REC's AAC 320.) A take in AAC 7.1 / 5.1 mode = the live video plus the
song span the page's audio clock played meanwhile, cut out of that track (no AAC encoding in the page).

FX (2026-12-15, user: "why it sounds so bad comparing to html that produces it"): the page plays its song through its
headphone-FX chain (by default 'soundfield': XBASS, lim+FAT, soundfield + headphone, reverb, bass regulator, maximizer;
measured on laser fear: the dry 7.1 folded to stereo was 8.8 dB under the page (~LUFS) with 10-15 dB less bass under
100 Hz). surround_fx.js runs that chain - the page's own worklet code, taken from the page - on the lanes before the
encode: one gain for all lanes in every dynamics stage, the reverb's tail on the side / rear lanes, the drive by the
page's rule from the loudest lane's first 8 s; pieces in parallel, seamless. M2G_REC_FX=0: the dry lanes as before.

The track is a seamless loop. The song (n samples) is resampled, band-limited (a periodic FFT resample: the song loops),
to the nearest whole number of 1024-sample AAC frames (at most 512 samples = 10.7 ms per loop away: 0.02 % for a
1-minute song), then encoded with ~2 s of its own end in front and its start behind, and only the song's own frames are
kept. Played as a ring, frame N-1 runs into frame 0 like any other two neighbours, so a take may start anywhere and
cross the loop point any number of times. The page stretches its video timestamps by the same factor (the movie runs
that much slower than real time; picture and sound stay together however long the take).

Cache: each file's first line holds a key (sha1 of the Sound / Common tabs, the data PNG, the NNA records if any,
surround51.py, VERSION, the mixer switches, the rate and the bitrates; and the FX: surround_fx.js, the page's FX
settings and its worklet code). A rebuild with the same key keeps the files.
mod_player.py: --no-rec-surround = none of this; --mp3s51's WAVs are used when that ran in the same build.
--binaural (2026-12-16; off by default, user: "go for it but gate it"): also PAGE_recbin.js, AAC 320 stereo = the 7.1
ring after the FX through surround_bin.py (the lanes as 3rd-order ambisonics, decoded with the SADIE KU100 filters of
Omnitone; limited to -1 dBFS); the page's REC menu then lists "AAC binaural" (REC_SURR.bin). Its key = the 7.1 key +
surround_bin.py's signature: the 7.1 / 5.1 keys, files and page config are the same with or without --binaural.
Nothing here plays audio. Python: /opt/anaconda3/bin/python3 -I -B (numpy); node for the FDK AAC wasm.
"""
import base64
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import tempfile
import time

import numpy as np

VERSION = 1
KBPS = {'71': 1120, '51': 800}           # 160 kbps per full-range channel (the stereo REC: AAC 320)
BANDWIDTH = 20000                       # Hz, as the stereo REC (REC_AAC_BW)
FRAME = 1024                            # AAC-LC samples per access unit
PRE_FRAMES = 96                         # ~2 s of the song's end in front of its start (encoder warm-up)
POST_FRAMES = 16                        # ~0.34 s of its start behind its end (the last frames' look-ahead)
LAYOUTS = (('71', 8, 'L R C LFE Lrear Rrear Ls Rs'), ('51', 6, 'L R C LFE Ls Rs'))
BIN = ('bin', 2, 'L R binaural: the 7.1 lanes as 3rd-order ambisonics, decoded with the SADIE KU100 filters')   # --binaural
BIN_KBPS = 320                          # the binaural track: AAC 320, as the stereo REC
HERE = os.path.dirname(os.path.abspath(__file__))
FX_JS = 'surround_fx.js'                # the page's FX chain on the lanes (node), next to this file


def log(msg):
    print(f"   [REC 7.1/5.1] {msg}", flush=True)


# ── the page side (emit_player) ──────────────────────────────────────────────
def sidecar_names(out_html):
    stem = os.path.splitext(os.path.basename(out_html))[0]
    return {'71': f'{stem}_rec71.js', '51': f'{stem}_rec51.js'}


def bin_name(out_html):
    """--binaural: the binaural track's file next to the page"""
    return os.path.splitext(os.path.basename(out_html))[0] + '_recbin.js'


def page_config(out_html, want, binaural=False):
    """The page's REC_SURR object: its track files, whether this build makes them, the bitrates. binaural (--binaural):
    + bin = PAGE_recbin.js (the REC menu's "AAC binaural"); without it the object is as before."""
    d = dict(sidecar_names(out_html))
    d.update(build=1 if want else 0, kbps=dict(KBPS))
    if binaural and want:
        d['bin'] = bin_name(out_html)
        d['kbps']['bin'] = BIN_KBPS
    return d


def register_page(g, out_html):
    pages = g.setdefault('_SREC_PAGES', [])
    p = os.path.abspath(out_html)
    if p not in pages:
        pages.append(p)


# ── build hooks ──────────────────────────────────────────────────────────────
def stash(g, args, base, mod=None, fmt=None):
    """Where --mp3s51 stashes its request (the build's base name known, the samples not yet declipped): the same
    request, kept as _SREC_REQ (surround51's own _S51_REQ is left alone). The render runs from run() at the end."""
    if getattr(args, 'no_rec_surround', False):
        return None
    import surround51 as s51
    req = s51.stash({}, args, base, mod, fmt)                # its request dict; None for one part of a split build
    g['_SREC_REQ'] = req
    g.setdefault('_SREC_T0', time.time())
    return req


def _tab_paths(req):
    t, b = req['tabs'], req['base']
    return (os.path.join(t, f'{b}_shadertoy_common.glsl'), os.path.join(t, f'{b}_shadertoy_sound.glsl'),
            os.path.join(t, f'{b}_player_data.png'))


def _full_req(g, req):
    """surround51.run_request's preparation of the request, with the WAVs going to a folder of our own."""
    import surround51 as s51
    r = dict(req)
    try:
        import mixrate as _mr
        r['sr'] = int(_mr.SR())
    except Exception:
        r['sr'] = 44100
    if r['fmt'] == 'it':
        r['model_samples'] = s51.samples_from_it(r['modfile'])
        if 'samples' not in r:                                 # the NNA engine indexes mikit's samples
            r['samples'] = r['model_samples']
            r['nna_csv'] = f"/tmp/{r['base']}_nna_tick.csv"
            r['nna_blob'] = f"/tmp/{r['base']}_nna.bin"
    r['name'] = re.sub(r'-(png|glsl)$', '', re.sub(r'_fullpng$', '', r['base']))
    r['se_path'] = os.path.join(os.path.dirname(os.path.abspath(g.get('__file__', __file__))), 'sound_exec.py')
    r['secs'] = 0                                               # always the whole song (the page loops all of it)
    r['encode'] = False                                         # no MP3 Surround here
    return r


def fx_signature(page):
    """what the FX step depends on: surround_fx.js, the page's FX settings and its embedded worklet code"""
    if os.environ.get('M2G_REC_FX', '1') == '0':
        return 'fx off'
    js = os.path.join(HERE, FX_JS)
    if not os.path.exists(js):
        return 'fx missing'
    h = hashlib.sha1(open(js, 'rb').read())
    try:
        html = open(page, encoding='utf-8', errors='replace').read()
    except OSError:
        html = ''
    for k in ('MODE_DEFAULT', 'XBASS_ON', 'XBASS_AMT', 'XBASS_POST', 'JS_PHATBASS', 'JS_FAT', 'JS_REVERB', 'JS_REVWET',
              'JS_AURA', 'JS_REVMODE', 'gLPF', 'gMIDS'):
        m = re.search(r'\b' + k + r'=("[a-z]+"|-?[0-9.]+|true|false)', html)
        h.update(f"{k}={m.group(1) if m else '-'};".encode())
    m = re.search(r'_SF_SRC="((?:[^"\\]|\\.)*)"', html)
    h.update(m.group(1).encode() if m else b'<no worklet>')
    return 'fx ' + h.hexdigest()


def cache_key(req, sr, geom=None, page=None):
    import surround51 as s51
    h = hashlib.sha1()
    if page:
        h.update(fx_signature(page).encode())
    h.update(f"surround_rec v{VERSION} {json.dumps(KBPS, sort_keys=True)} bw {BANDWIDTH} pre {PRE_FRAMES} "
             f"post {POST_FRAMES} sr {sr} page {geom}\n".encode())
    h.update(json.dumps({k: str(req.get(k)) for k in ('mix', 'level', 'hard', 'lfe', 'depth', 'kit')},
                        sort_keys=True).encode())
    paths = list(_tab_paths(req)) + [os.path.abspath(s51.__file__)]
    if req.get('fmt') == 'it':
        paths += [f"/tmp/{req['base']}_nna_tick.csv", f"/tmp/{req['base']}_nna.bin"]
    for p in paths:
        h.update(os.path.basename(p).encode())
        if os.path.exists(p):
            with open(p, 'rb') as f:
                for blk in iter(lambda: f.read(1 << 22), b''):
                    h.update(blk)
        else:
            h.update(b'<missing>')
    return h.hexdigest()


def read_key(path):
    try:
        with open(path, 'rb') as f:
            m = re.search(rb'key=([0-9a-f]{40})', f.read(400))
        return m.group(1).decode() if m else None
    except OSError:
        return None


def read_wav_f32(path):
    """(memmap [n, ch] float32, rate) of a float WAV (surround51's write_wav: IEEE float, EXTENSIBLE)."""
    with open(path, 'rb') as f:
        hdr = f.read(12)
        if hdr[:4] != b'RIFF' or hdr[8:12] != b'WAVE':
            raise RuntimeError(f'{path}: not a WAV')
        ch = sr = bits = None
        while True:
            c = f.read(8)
            if len(c) < 8:
                raise RuntimeError(f'{path}: no data chunk')
            cid, size = c[:4], struct.unpack('<I', c[4:])[0]
            if cid == b'fmt ':
                fm = f.read(size)
                tag, ch, sr = struct.unpack('<HHI', fm[:8])
                bits = struct.unpack('<H', fm[14:16])[0]
                if tag == 0xFFFE:
                    tag = struct.unpack('<H', fm[24:26])[0]
                if tag != 3 or bits != 32:
                    raise RuntimeError(f'{path}: not 32-bit float')
            elif cid == b'data':
                off = f.tell()
                break
            else:
                f.seek(size + (size & 1), 1)
    n = size // (4 * ch)
    return np.memmap(path, np.float32, 'r', off, (n, ch)), sr


def find_or_render(g, req, sr):
    """{'71': wav, '51': wav} of this build's song, and the temp folder to remove afterwards (None if none)."""
    import surround51 as s51
    common_p, sound_p, _png = _tab_paths(req)
    song_s = None
    try:
        common, sound = open(common_p).read(), open(sound_p).read()
        song_s = s51.song_seconds(common, sound, sr, s51.detect_engine(common, sound))
    except Exception:
        pass
    s5 = g.get('_S51_REQ')                                      # --mp3s51 ran in this build: its WAVs
    if s5 and song_s:
        name = re.sub(r'-(png|glsl)$', '', re.sub(r'_fullpng$', '', s5['base']))
        out_dir = os.getcwd() if g.get('_WAV_REQ') else s5['tabs']
        got = {}
        for lay, fn in (('71', f'{name}_71.wav'), ('51', f'{name}_51.wav')):
            p = os.path.join(out_dir, fn)
            try:
                if os.path.getmtime(p) >= (g.get('_SREC_T0') or 0):
                    x, wsr = read_wav_f32(p)
                    if wsr == sr and abs(x.shape[0] / float(sr) - song_s) < 0.01:
                        got[lay] = p
                    del x
            except (OSError, RuntimeError):
                pass
        if got.get('51'):
            log("using --mp3s51's " + ', '.join(os.path.basename(v) for v in got.values()))
            return got, None
    r = _full_req(g, req)
    tmp = tempfile.mkdtemp(prefix='m2g_recsurr_')
    r['out_dir'] = tmp
    log(f"rendering the song in 7.1 + 5.1 for the REC menu ({os.path.basename(r['modfile'])}; "
        f"the WAVs go to {tmp}, removed afterwards; --no-rec-surround skips this) ...")
    res = s51.build51(r)
    return {'71': res.get('wav71'), '51': res.get('wav')}, tmp


def page_geometry(page, req, sr):
    """(Lp, Ls, I): how the page lays its song out in its sound buffer, so a track can match it sample for sample.
    Lp = the buffer = the page's loop: the engine's mPlayTime x rate, truncated as WebAudio's createBuffer does
    (mod_player.py makes it max(180 s, the song by every measure), so it can run past the song); Ls = where the sound
    shader wraps the song inside the buffer (pattern engine: play_samp %= PNG_SONG_SAMPS) or None (the IT NNA engine
    plays silence after its last tick); I = the intro silence (samples)."""
    with open(page, encoding='utf-8', errors='replace') as f:
        h = f.read()
    m = re.search(r'this\.mPlayTime = ([0-9.]+);', h)
    if not m:
        raise RuntimeError(f'{os.path.basename(page)}: no mPlayTime in the page')
    Lp = int(float(m.group(1)) * sr)
    common_p, sound_p, _png = _tab_paths(req)
    t = open(common_p, encoding='utf-8').read() + '\n' + open(sound_p, encoding='utf-8').read()
    defs = dict(re.findall(r'#define[ \t]+(\w+)[ \t]+([0-9]+(?:\.[0-9]*)?)\b', t))
    I = int(float(defs.get('INTRO_SILENCE_S', 0) or 0) * sr)
    Ls = None
    w = re.search(r'play_samp\s*%=\s*(\w+)\s*;', t)
    if w:
        nm = w.group(1)
        if nm in defs:
            Ls = int(float(defs[nm]))
        elif nm.isdigit():
            Ls = int(nm)
        elif nm == 'SONG_DURATION_SAMPS' and 'TOTAL_TICKS' in defs and float(defs.get('TICKS_PER_SEC', 0) or 0) > 0:
            Ls = int(float(defs['TOTAL_TICKS']) / float(defs['TICKS_PER_SEC']) * sr)
        else:
            log(f"the sound tab wraps at {nm}, which this script cannot read: the track is not wrapped")
    return Lp, Ls, I


def page_loop(xc, geom):
    """one channel of the render (shader samples 0 .. n-1) -> the page's buffer (Lp samples): the render, then what the
    shader plays past it - the song again from its wrap (Ls) or silence. Past the render inside a wrap: silence."""
    Lp, Ls, I = geom
    n = len(xc)
    y = np.zeros(Lp, np.float64)
    if not Ls or Ls <= 0:
        k = min(n, Lp)
        y[:k] = xc[:k]
        return y
    k = min(n, Lp, I + Ls)
    y[:k] = xc[:k]
    seg = np.zeros(Ls, np.float64)
    m = max(0, min(Ls, n - I))
    seg[:m] = xc[I:I + m]
    u = I + Ls
    while u < Lp:
        k = min(Ls, Lp - u)
        y[u:u + k] = seg[:k]
        u += k
    return y


def loop_note(nr, geom, sr):
    """what page_loop did past (or before) the end of a render of nr samples, in words"""
    Lp, Ls, I = geom
    end = min(Lp, I + Ls) if Ls and Ls > 0 else Lp      # the first pass: the render up to here
    parts = []
    if end < nr:
        parts.append(f"its last {(nr - end) / float(sr):.3f} s left out (" +
                     ('the page\'s loop ends there' if end == Lp else 'the shader wraps the song there') + ")")
    if end > nr:
        parts.append(f"{(end - nr) / float(sr):.3f} s of silence added")
    if end < Lp:
        parts.append(f"{(Lp - end) / float(sr):.3f} s of the song again (the shader wraps it every {Ls / float(sr):.3f} s)")
    return ('; '.join(parts) + ' - as the page plays it') if parts else 'the same length'


def _fft():
    """scipy.fft when the build has it (the package's requirements.txt lists scipy), else numpy.fft. 2026-12-15: on a
    loop length with a large prime factor scipy is ~10x faster - laser fear's 535.07 s loop (25683360 = 2^5 3 5 53507)
    into a 25081-frame ring (3583 is prime): numpy 14.4 s a channel, scipy 1.5 s, the same numbers to -297 dB."""
    try:
        import scipy.fft as f
        return f
    except Exception:
        return np.fft


def ring_pcm(x, n_out, geom=None):
    """x [n, ch] (the render; with geom: laid out as the page's buffer first, see page_loop) -> [n_out, ch] float32:
    one loop resampled band-limited (periodic) to n_out samples."""
    n, ch = x.shape
    if geom:
        n = geom[0]
    fft = _fft()
    y = np.empty((n_out, ch), np.float32)
    for c in range(ch):
        xc = np.asarray(x[:, c], np.float64)
        if geom:
            xc = page_loop(xc, geom)
        if n_out == n:
            y[:, c] = xc
            continue
        X = fft.rfft(xc)
        m = min(len(X), n_out // 2 + 1) - 1                        # the shorter spectrum, without its Nyquist bin
        Y = np.zeros(n_out // 2 + 1, np.complex128)
        Y[:m] = X[:m]
        y[:, c] = fft.irfft(Y, n=n_out) * (n_out / float(n))
        del X, Y, xc
    return y


def _write_span(f, y, s, e):
    """ring samples s .. e (may run past either end: the ring wraps) to f, interleaved little-endian float32."""
    P = y.shape[0]
    a = s
    while a < e:
        lo = a % P
        k = min(e - a, P - lo, 1 << 18)
        f.write(np.ascontiguousarray(y[lo:lo + k], '<f4').tobytes())
        a += k


def encoder_jobs(N):
    """parallel FDK encoders: 2 at nice 19 while audio plays on this Mac (as surround51's render), else up to 6; each
    piece at least ~30 s long."""
    try:
        import surround51 as s51
        playing = s51.audio_playing()
    except Exception:
        playing = False
    cap = 2 if playing else max(2, min(6, (os.cpu_count() or 4) // 2))
    force = int(os.environ.get('M2G_REC_JOBS') or 0)             # tests: that many pieces (each >= 64 frames)
    if force > 0:
        return max(1, min(force, N // 64)), playing
    return max(1, min(cap, N // 1400)), playing


def encode_ring(y, ch, sr, lay, work, kbps=None):
    """y [P, ch] (P = N * 1024) -> (info dict, the N access units of the loop as bytes, their sizes).
    The ring is cut into J pieces at frame boundaries, each encoded on its own (in parallel) with ~2 s of what comes
    before it in front and a little of what follows behind; only its own frames are kept. Piece j's last frame runs
    into piece j+1's first one like the ring's last frame into its first (the joint the loop test checks)."""
    P = y.shape[0]
    N = P // FRAME
    enc_js = os.path.join(HERE, 'surround_rec_enc.js')
    node = node_bin()
    if not node:
        raise RuntimeError(NO_NODE)
    J, playing = encoder_jobs(N)
    cuts = [round(N * j / J) for j in range(J + 1)]
    procs = []
    for j in range(J):
        a, b = cuts[j], cuts[j + 1]
        inp = os.path.join(work, f'ring{lay}_{j}.f32')
        with open(inp, 'wb') as f:
            _write_span(f, y, (a - PRE_FRAMES) * FRAME, (b + POST_FRAMES) * FRAME)
        outp = os.path.join(work, f'ring{lay}_{j}')
        cmd = ([shutil.which('nice') or '/usr/bin/nice', '-n', '19'] if playing else []) + \
              [node, enc_js, str(ch), str(sr), str((kbps or KBPS[lay]) * 1000), str(BANDWIDTH), outp]
        fin = open(inp, 'rb')
        procs.append((subprocess.Popen(cmd, stdin=fin), fin, inp, outp, b - a))
    info0, parts, rsz, clipped = None, [], [], 0
    for p, fin, inp, outp, nf in procs:
        rc = p.wait()
        fin.close()
        os.remove(inp)
        if rc != 0:
            raise RuntimeError(f'the FDK AAC encoder (node) failed, exit {rc}')
        with open(outp + '.json') as f:
            info = json.load(f)
        with open(outp + '.aus', 'rb') as f:
            aus = f.read()
        sizes = info['sizes']
        if len(sizes) < PRE_FRAMES + nf:
            raise RuntimeError(f'the encoder gave {len(sizes)} frames, {PRE_FRAMES + nf} needed')
        if info0 is None:
            info0 = info
        elif info['asc'] != info0['asc'] or info['delay'] != info0['delay']:
            raise RuntimeError('the encoder pieces disagree (ASC / delay)')
        offs = np.concatenate([[0], np.cumsum(sizes)])
        parts.append(aus[int(offs[PRE_FRAMES]):int(offs[PRE_FRAMES + nf])])
        rsz += sizes[PRE_FRAMES:PRE_FRAMES + nf]
        clipped += int(info.get('clipped') or 0)
    if max(rsz) > 0xFFFF:
        raise RuntimeError('an access unit over 64 KB')
    info0 = dict(info0, clipped=clipped, pieces=J)
    return info0, b''.join(parts), rsz


def _lane_energy(y):
    out = []
    for c in range(y.shape[1]):
        v = y[:, c].astype(np.float64)
        out.append(float(np.dot(v, v)))
    return out


def apply_fx(y, ch, sr, page, work, lay):
    """the page's FX chain on the ring (surround_fx.js, run by node in pieces): y [P, ch] float32, changed in place.
    Returns the summary (dict) or None (M2G_REC_FX=0, or no surround_fx.js: the dry lanes)."""
    if os.environ.get('M2G_REC_FX', '1') == '0':
        log(f"{lay[0]}.{lay[1]}: M2G_REC_FX=0: the dry lanes, without the page's FX")
        return None
    js = os.path.join(HERE, FX_JS)
    if not os.path.exists(js):
        log(f"{lay[0]}.{lay[1]}: {FX_JS} is not next to surround_rec.py: the dry lanes, without the page's FX")
        return None
    t0 = time.time()
    P = y.shape[0]
    N = P // FRAME
    J, playing = encoder_jobs(N)
    src = os.path.join(work, f'fx_in_{lay}.f32')
    with open(src, 'wb') as f:
        _write_span(f, y, 0, P)
    e_in = _lane_energy(y)
    bounds = [int(round(N * j / float(J))) * FRAME for j in range(J + 1)]
    runs = []
    try:
        for j in range(J):
            out = os.path.join(work, f'fx_out_{lay}_{j}.f32')
            cmd = [node_bin(), js, page, 'page', src, out, str(ch), str(sr), '-', str(bounds[j]),
                   str(bounds[j + 1] - bounds[j])]
            if playing:
                cmd = ['nice', '-n', '19'] + cmd
            runs.append((subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True), out, j))
        infos, bad = [], None
        for p, out, j in runs:
            so, se = p.communicate()
            try:
                if p.returncode:
                    raise ValueError((se or so).strip()[-400:])
                infos.append(json.loads(so.strip().splitlines()[-1]))
            except (ValueError, IndexError) as e:
                bad = bad or f"piece {j + 1} of {J}: {e or 'no summary line'}"
        if bad:                                             # y untouched: the dry lanes, as before the FX
            log(f"{lay[0]}.{lay[1]}: {FX_JS} failed ({bad}): the dry lanes, without the page's FX")
            return None
        for p, out, j in runs:
            y[bounds[j]:bounds[j + 1]] = np.fromfile(out, '<f4').reshape(-1, ch)
    finally:
        for p, out, j in runs:
            if p.poll() is None:
                p.kill()
            if os.path.exists(out):
                os.remove(out)
        if os.path.exists(src):
            os.remove(src)
    e_out = _lane_energy(y)
    i0 = infos[0]
    on = [k for k, v in i0['stages'].items() if v]
    db = lambda a, b: 10 * np.log10((a + 1e-30) / (b + 1e-30))
    fx = dict(mode=i0['mode'], boost=i0['boost'], pk=i0.get('pk'), pkSecs=i0.get('pkSecs'), latency=i0['latency'],
              stages=on, pieces=J, rmsGainDb=round(db(sum(e_out), sum(e_in)), 2),
              peakDb=max(x['peakOutDb'] for x in infos), maxiMinDb=min(x['maxiMinGainDb'] for x in infos),
              secs=round(time.time() - t0, 1))
    mode = {0: 'off', 1: 'maxi', 2: 'soundfield'}.get(fx['mode'], str(fx['mode']))
    quiet = P * 1e-12                                       # a lane under -120 dBFS RMS before the FX: its level after
    lanes = ' '.join(f"{db(a, b):+.1f}" if b > quiet else (f"({db(a, P):.0f} dBFS)" if a > quiet else "-")
                     for a, b in zip(e_out, e_in))
    log(f"{lay[0]}.{lay[1]}: the page's FX ({mode}: {', '.join(on) or 'nothing'}) on the lanes: drive x{fx['boost']} "
        f"(the page's rule on the lanes' stereo fold: peak {fx['pk']} over its first {fx['pkSecs']} s), RMS "
        f"{fx['rmsGainDb']:+.1f} dB (per lane {lanes}), peak "
        f"{fx['peakDb']:.1f} dBFS, latency {fx['latency']} taken out; {J} piece(s), {fx['secs']} s")
    return fx


def lay_name(lay):
    return 'binaural' if lay == 'bin' else f'{lay[0]}.{lay[1]}'


def sidecar_text(lay, ch, desc, sr, info, ring, rsz, n, P, key, name, fx=None, kbps=None, extra=None):
    rec = dict(v=VERSION, layout=lay, desc=desc, ch=ch, sr=sr, kbps=kbps or KBPS[lay], bitrate=info['bitrate'],
               bandwidth=info['bandwidth'], chmode=info['channelMode'], delay=info['delay'],
               frames=len(rsz), period=P, songSamples=n, song=name,
               made=time.strftime('%Y-%m-%d %H:%M:%S'), asc=info['asc'],
               sizes=base64.b64encode(np.asarray(rsz, '<u2').tobytes()).decode('ascii'),
               aus=base64.b64encode(ring).decode('ascii'))
    if fx:
        rec['fx'] = fx
    if extra:
        rec.update(extra)
    return (f"/* mod2glsl REC track v{VERSION} layout={lay} key={key} - the AAC {lay_name(lay)} of {name} for this "
            f"page's REC menu (surround_rec.py). Not a program: data. */\n"
            f"(function(w){{var T=w.__M2G_RECSURR=w.__M2G_RECSURR||{{}};T[\"{lay}\"]={json.dumps(rec)};}})"
            f"(typeof window!==\"undefined\"?window:this);\n")


NO_NODE = 'node (Node.js) not found: it runs the FDK AAC encoder (brew install node)'


def node_bin():
    """the node that runs surround_rec_enc.js, or None"""
    for c in (shutil.which('node'), '/opt/homebrew/bin/node', '/usr/local/bin/node'):
        if c and os.path.exists(c):
            return c
    return None


def mark_pages(g, why):
    """A build that could not make the tracks says so on its page: REC_SURR gets build 0 and the reason, so the REC
    menu greys AAC 7.1 / 5.1 out with the reason on hover (instead of a "file not next to this page" error on a pick).
    Only pages missing a track file are changed; tracks from an earlier build stay usable."""
    req = g.get('_SREC_REQ') or {}
    for pg in [p for p in (g.get('_SREC_PAGES') or []) if os.path.exists(p)]:
        if req.get('base') and not os.path.basename(pg).startswith(req['base']):
            continue
        names = sidecar_names(pg)
        if all(os.path.exists(os.path.join(os.path.dirname(pg), names[l])) for l, _c, _d in LAYOUTS):
            continue
        try:
            with open(pg, encoding='utf-8') as f:
                html = f.read()
            m = re.search(r'var REC_SURR=(\{.*?\});', html)
            if not m:
                continue
            cfg = json.loads(m.group(1))
            cfg['build'] = 0
            cfg['why'] = f"this build could not make the 7.1 / 5.1 tracks ({why}); its log has the line 'REC 7.1 / 5.1 tracks skipped'"
            js = json.dumps(cfg).replace('<', '\\u003c')
            with open(pg + '.part', 'w', encoding='utf-8') as f:
                f.write(html[:m.start(1)] + js + html[m.end(1):])
            os.replace(pg + '.part', pg)
            log(f'{os.path.basename(pg)}: its REC menu shows AAC 7.1 / 5.1 greyed out, with the reason')
        except Exception as e:
            log(f'{os.path.basename(pg)}: could not note the missing tracks on the page ({e})')


def mark_bin(pages, why):
    """--binaural: the binaural track could not be made: its REC menu item is greyed out with the reason
    (REC_SURR.binWhy) on the pages that list it. The 7.1 / 5.1 are left alone."""
    for pg in pages:
        try:
            with open(pg, encoding='utf-8') as f:
                html = f.read()
            m = re.search(r'var REC_SURR=(\{.*?\});', html)
            if not m:
                continue
            cfg = json.loads(m.group(1))
            if not cfg.get('bin'):
                continue
            cfg['binWhy'] = why
            js = json.dumps(cfg).replace('<', '\\u003c')
            with open(pg + '.part', 'w', encoding='utf-8') as f:
                f.write(html[:m.start(1)] + js + html[m.end(1):])
            os.replace(pg + '.part', pg)
            log(f'{os.path.basename(pg)}: its REC menu shows AAC binaural greyed out, with the reason')
        except Exception as e:
            log(f'{os.path.basename(pg)}: could not note the missing binaural track on the page ({e})')


def bin_track(sbin, y, sr, n, P, key, name, fps, work, fx=None):
    """--binaural: the 7.1 ring y [P, 8] (after the page's FX) -> surround_bin.ring (SADIE order 3, limited to -1 dBFS)
    -> AAC 320 stereo -> PAGE_recbin.js at every path in fps"""
    t1 = time.time()
    yb, binfo = sbin.ring(y, sr)
    lim = binfo['limiter']
    log(f"binaural: the 7.1 lanes through the SADIE KU100 filters (order 3, the LFE left out, the frontal delay of "
        f"{binfo['delay']} samples taken out): power {binfo['powerVsLanesDb']:+.2f} dB vs the lanes', "
        f"{'trim %+.1f dB (M2G_BIN_TRIM), ' % binfo['trimDb'] if binfo.get('trimDb') else ''}peak "
        f"{lim['peakInDb']:+.2f} dBFS -> limited to {lim['ceilDb']:.0f} dBFS (lowest gain {lim['minGainDb']:+.2f} dB, "
        f"under -1 dB {lim['pctUnder1dB']:.2f} % of the time, {lim['gainEnergyDb']:+.2f} dB of the energy); "
        f"{binfo['secs']} s")
    info, ring, rsz = encode_ring(yb, 2, sr, 'bin', work, kbps=BIN_KBPS)
    del yb
    txt = sidecar_text('bin', 2, BIN[2], sr, info, ring, rsz, n, P, key, name, fx, kbps=BIN_KBPS,
                       extra=dict(binaural=binfo))
    for fp in fps:
        with open(fp + '.part', 'w', encoding='ascii') as f:
            f.write(txt)
        os.replace(fp + '.part', fp)
        log(f"wrote {fp} ({os.path.getsize(fp) / 1e6:.1f} MB: AAC binaural {info['bitrate'] / 1000:.0f} kbps, "
            f"{len(rsz)} frames = {P / float(sr):.2f} s loop ({info['pieces']} encoder piece(s)); FDK chmode "
            f"{info['channelMode']}, delay {info['delay']}, bandwidth {info['bandwidth']} Hz"
            f"{', CLIPPED %d' % info['clipped'] if info.get('clipped') else ''}; {time.time() - t1:.1f} s)")


def run(g):
    """mod_player.py's final `finally` (after --mp3s51, before --wav's render and the sweep). A failure is noted on the
    page (mark_pages) and raised on to the build's log line."""
    try:
        return _run(g)
    except Exception as e:
        mark_pages(g, str(e)[:300] or type(e).__name__)
        raise


def _run(g):
    req = g.get('_SREC_REQ')
    pages = [p for p in (g.get('_SREC_PAGES') or []) if os.path.exists(p)]
    if not req or not pages:
        return None
    mine = [p for p in pages if os.path.basename(p).startswith(req['base'])]
    if not mine:
        log(f"no player page of {req['base']} in this build: no tracks")
        return None
    t_all = time.time()
    try:
        import mixrate as _mr
        sr = int(_mr.SR())
    except Exception:
        sr = 44100
    geom = page_geometry(mine[0], req, sr)
    for pg in mine[1:]:
        if page_geometry(pg, req, sr) != geom:
            log(f"{os.path.basename(pg)} loops its sound differently from {os.path.basename(mine[0])}: its REC 7.1 / "
                f"5.1 may refuse the track")
    key = cache_key(req, sr, geom, mine[0])
    sbin, key_bin = None, None
    if g.get('_SREC_BIN'):                                  # --binaural (2026-12-16): PAGE_recbin.js as well
        try:
            import surround_bin as sbin
            key_bin = hashlib.sha1(f'{key} binaural {sbin.signature()} kbps {BIN_KBPS}'.encode()).hexdigest()
        except Exception as e:
            sbin = None
            log(f"--binaural: surround_bin.py / sadie_toa_hrir.npz not usable ({e}): no binaural track")
            mark_bin(mine, f"this build could not make the binaural track ({str(e)[:300]})")
    todo = {}
    for pg in mine:
        names = sidecar_names(pg)
        for lay, _ch, _d in LAYOUTS:
            fp = os.path.join(os.path.dirname(pg), names[lay])
            if read_key(fp) != key:
                todo.setdefault(lay, []).append(fp)
        if key_bin:
            fp = os.path.join(os.path.dirname(pg), bin_name(pg))
            if read_key(fp) != key_bin:
                todo.setdefault('bin', []).append(fp)
    if not todo:
        log('the tracks next to ' + ', '.join(os.path.basename(p) for p in mine) + ' are up to date (same song, '
            'mixer and bitrates): kept')
        return None
    if not node_bin():                                      # before the render: no node, no encode
        raise RuntimeError(NO_NODE)
    wavs, tmp = find_or_render(g, req, sr)
    work = tempfile.mkdtemp(prefix='m2g_recenc_')
    name = re.sub(r'-(png|glsl)$', '', re.sub(r'_fullpng$', '', req['base']))
    try:
        for lay, ch, desc in LAYOUTS:
            mk_bin = lay == '71' and 'bin' in todo              # --binaural: made from the 7.1 ring after the FX
            if lay not in todo and not mk_bin:
                continue
            wav = wavs.get(lay)
            if not wav or not os.path.exists(wav):
                log(f"no {lay[0]}.{lay[1]} render (--s51-mix ring makes no 7.1): no {lay[0]}.{lay[1]} track"
                    + (" and no binaural one" if mk_bin else ""))
                if mk_bin:
                    mark_bin(mine, "this build made no 7.1 render (--s51-mix ring); the binaural track is made from it")
                continue
            t1 = time.time()
            x, wsr = read_wav_f32(wav)
            if wsr != sr:
                log(f"{os.path.basename(wav)} is at {wsr} Hz, the build at {sr} Hz: using {wsr}")
            nr = x.shape[0]
            if wsr != sr:                                   # the page's loop at the render's rate
                geom = page_geometry(mine[0], req, wsr)
            n = geom[0]
            N = max(1, int(round(n / float(FRAME))))
            P = N * FRAME
            t_rs = time.time()
            y = ring_pcm(x, P, geom)
            t_rs = time.time() - t_rs
            del x
            if n != nr:
                log(f"{lay[0]}.{lay[1]}: the page loops its sound every {n / float(wsr):.3f} s, the render is "
                    f"{nr / float(wsr):.3f} s: {loop_note(nr, geom, wsr)}")
            fx = apply_fx(y, ch, wsr, mine[0], work, lay)
            pk = float(np.max(np.abs(y))) if y.size else 0.0
            if pk > 10 ** (-0.1 / 20):                          # resampling overshoot past -0.1 dBFS: turn down
                y *= np.float32(10 ** (-0.1 / 20) / pk)
                if pk > 10 ** (-0.09 / 20):                     # the FX's own ceiling is -0.1 dBFS: no note for a hair over it
                    log(f"{lay[0]}.{lay[1]}: peak {20 * np.log10(pk):+.2f} dBFS after the {'FX' if fx else 'resample'}, "
                        f"turned down to -0.1 dBFS")
            if mk_bin:
                try:
                    bin_track(sbin, y, wsr, n, P, key_bin, name, todo['bin'], work, fx)
                except Exception as e:
                    log(f"binaural track skipped ({str(e)[:300] or type(e).__name__})")
                    mark_bin(mine, f"this build could not make the binaural track ({str(e)[:300] or type(e).__name__})")
            if lay not in todo:
                del y
                continue
            info, ring, rsz = encode_ring(y, ch, wsr, lay, work)
            del y
            txt = sidecar_text(lay, ch, desc, wsr, info, ring, rsz, n, P, key, name, fx)
            for fp in todo[lay]:
                with open(fp + '.part', 'w', encoding='ascii') as f:
                    f.write(txt)
                os.replace(fp + '.part', fp)
                log(f"wrote {fp} ({os.path.getsize(fp) / 1e6:.1f} MB: AAC {lay[0]}.{lay[1]} "
                    f"{info['bitrate'] / 1000:.0f} kbps, {len(rsz)} frames = {P / float(wsr):.2f} s loop ({info['pieces']} encoder piece(s)); the page's loop "
                    f"{n / float(wsr):.3f} s, x{P / float(n):.6f}; FDK chmode {info['channelMode']}, delay "
                    f"{info['delay']}, bandwidth {info['bandwidth']} Hz{', CLIPPED %d' % info['clipped'] if info.get('clipped') else ''}; "
                    f"{time.time() - t1:.1f} s, of it the resample {t_rs:.1f} s)")
    finally:
        shutil.rmtree(work, ignore_errors=True)
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)
    log(f"done in {time.time() - t_all:.1f} s")
    return True
