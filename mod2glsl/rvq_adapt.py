"""--bitrate-adaptive FLOOR (user 2026-12-19): each sample's RVQ tier goes from FLOOR up to ultra by its HF share.

HF share = the part of a sample's energy above 1/4 of its own band (its original band: a sample decimated x2/x4
before the encoder is measured against the band it had). Not the peak: how much of the sound is HF vs mids/lows.

Layout: tiers sit in contiguous vector ranges, most HF first, each with its own code width. One nested codebook
pair: tier t indexes the first K1(t) / K2(t) entries, and each tier's slice is trained on that tier's vectors with
the lower slices frozen. getSample() picks the width and bit base with two compares.
"""
import numpy as np

TABLE = {'lo': (128, 64), 'med': (256, 128), 'hi': (512, 256), 'ultra': (1024, 512)}
ORDER = ('lo', 'med', 'hi', 'ultra')
HF_EDGES = (0.04, 0.12, 0.35)   # HF share: < 4 % lo, < 12 % med, < 35 % hi, else ultra

STATE = {}


def install(vqmod, floor, decim=None, log=print):
    """Swap the encoder's sample coder and patch its GLSL decoder. decim: callable -> {sample index: factor}."""
    STATE.clear()
    STATE.update(floor=floor, decim=decim, log=log)
    vqmod.encode_samples_vq2d = encode
    orig_build = vqmod.build_glsl

    def build_glsl(*a, **k):
        return patch_glsl(orig_build(*a, **k))

    vqmod.build_glsl = build_glsl


def hf_share(x, cut=0.25):
    """Energy share above cut x Nyquist, Welch average over the whole sample."""
    x = np.asarray(x, dtype=np.float64)
    if x.size < 32 or cut >= 1.0:
        return 0.0
    x = x - x.mean()
    n = 1024
    if x.size < n:
        n = 1 << int(np.log2(x.size))
    w = np.hanning(n)
    p = np.zeros(n // 2 + 1)
    for s in range(0, x.size - n + 1, n // 2):
        p += np.abs(np.fft.rfft(x[s:s + n] * w)) ** 2
    k = int(round(len(p) * cut))
    return float(p[k:].sum() / (p.sum() + 1e-12))


def level_of(h, floor):
    lv = sum(1 for e in HF_EDGES if h >= e)
    return max(lv, ORDER.index(floor))


def _nearest(X, C, chunk=4096):
    cc = (C * C).sum(1)
    idx = np.empty(len(X), dtype=np.int64)
    d2 = np.empty(len(X))
    for s in range(0, len(X), chunk):
        xb = X[s:s + chunk]
        d = cc[None, :] - 2.0 * (xb @ C.T)
        j = d.argmin(1)
        idx[s:s + chunk] = j
        d2[s:s + chunk] = d[np.arange(len(xb)), j] + (xb * xb).sum(1)
    return idx, d2


def _train_slice(X, w, frozen, k_new, seed, iters=20):
    """k_new new centroids for X; the frozen rows take part in the assignment but stay fixed."""
    d = X.shape[1]
    if k_new <= 0:
        return np.zeros((0, d))
    if len(X) <= k_new:
        out = np.zeros((k_new, d))
        out[:len(X)] = X
        return out
    from sklearn.cluster import MiniBatchKMeans
    km = MiniBatchKMeans(n_clusters=k_new, n_init=3, max_iter=60, batch_size=8192,
                         random_state=seed, reassignment_ratio=0.01)
    km.fit(X, sample_weight=w)
    new = np.asarray(km.cluster_centers_, dtype=np.float64)[:k_new].copy()
    nf = len(frozen)
    ww = np.ones(len(X)) if w is None else np.asarray(w, dtype=np.float64)
    for _ in range(iters):
        C = np.vstack([frozen, new]) if nf else new
        idx, d2 = _nearest(X, C)
        sel = idx >= nf
        j = idx[sel] - nf
        wj = ww[sel]
        den = np.bincount(j, weights=wj, minlength=k_new)
        num = np.stack([np.bincount(j, weights=X[sel, c] * wj, minlength=k_new) for c in range(d)], 1)
        full = den > 0
        new[full] = num[full] / den[full, None]
        if (~full).any():
            worst = np.argsort(d2)[::-1][:int((~full).sum())]
            new[~full] = X[worst]
    return new


def _q8(c):
    return np.clip(np.round(c * 128.0), -128, 127) / 128.0


def encode(mod, K=256, weighted=True, downsample=2, bitrate='med', vec_dim=2, no_rvq2=False):
    """Drop-in for encode_samples_vq2d: same stream rules (stride DS, loop-seam guard, 8-sample pads)."""
    log = STATE.get('log', print)
    floor = STATE.get('floor', 'med')
    dec = STATE.get('decim')
    dec = dict(dec() if callable(dec) else (dec or {}))
    items = []
    for i, (s, rb) in enumerate(zip(mod.samples_info, mod.sample_bytes)):
        if s['length'] > 0:
            raw = np.frombuffer(rb, dtype=np.int8).astype(np.float32) / 128.0
            f = int(dec.get(i, 1) or 1)
            h = hf_share(raw, min(1.0, 0.25 * f))
            items.append((level_of(h, floor), i, s, raw, h))
        else:
            items.append((ORDER.index(floor), i, s, None, 0.0))

    starts = [0] * len(items)
    sample_ds = [downsample] * len(items)
    concat = []
    spans = []   # (level, first vector, end vector)
    for lv, i, s, raw, h in sorted(items, key=lambda t: (-t[0], t[1])):
        starts[i] = len(concat)
        if raw is not None:
            ds = raw[::downsample].copy() if downsample > 1 else raw.copy()
            concat.extend(ds.tolist())
            loop_len_raw = int(s.get('loop_len', 0) or 0)
            if loop_len_raw > 4:
                loop_start_ds = int(s.get('loop_start', 0) or 0) // downsample
                pad_count = (vec_dim - len(concat) % vec_dim) % vec_dim + 8
                wrap = []
                if loop_start_ds < len(ds):
                    take = min(pad_count, len(ds) - loop_start_ds)
                    wrap.extend(ds.tolist()[loop_start_ds:loop_start_ds + take])
                while len(wrap) < pad_count:
                    wrap.append(0)
                concat.extend(wrap)
            else:
                while len(concat) % vec_dim:
                    concat.append(0)
                concat.extend([0] * 8)
        else:
            while len(concat) % vec_dim:
                concat.append(0)
            concat.extend([0] * 8)
        spans.append((lv, starts[i] // vec_dim, len(concat) // vec_dim))
    while len(concat) % vec_dim:
        concat.append(0)
    total_samples = len(concat)
    V = np.array(concat, dtype=np.float64).reshape(-1, vec_dim)
    n = len(V)
    lvv = np.zeros(n, dtype=np.int64)
    for lv, a, b in spans:
        lvv[a:b] = lv
    if spans:
        lvv[spans[-1][2]:] = spans[-1][0]

    present = sorted(set(int(x) for x in lvv))
    top = present[-1]
    K1max, K2max = TABLE[ORDER[top]]
    if no_rvq2:
        K2max = 0
    w1 = None
    if weighted:
        w1 = np.abs(V[:, -1] - V[:, 0]) + 1.0
        w1 /= w1.mean()

    # stage 1: nested slices, lowest tier first
    C1 = np.zeros((0, vec_dim))
    for lv in present:
        m = lvv == lv
        k_end = TABLE[ORDER[lv]][0]
        new = _train_slice(V[m], None if w1 is None else w1[m], C1, k_end - len(C1), seed=lv)
        C1 = np.vstack([C1, _q8(new)])
    code1 = np.zeros(n, dtype=np.int64)
    for lv in present:
        m = np.where(lvv == lv)[0]
        code1[m] = _nearest(V[m], C1[:TABLE[ORDER[lv]][0]])[0]
    R = V - C1[code1]

    # stage 2: same nesting on the residual
    C2 = np.zeros((0, vec_dim))
    code2 = np.zeros(n, dtype=np.int64)
    if not no_rvq2:
        for lv in present:
            m = lvv == lv
            k_end = TABLE[ORDER[lv]][1]
            new = _train_slice(R[m], None, C2, k_end - len(C2), seed=10 + lv)
            C2 = np.vstack([C2, _q8(new)])
        for lv in present:
            m = np.where(lvv == lv)[0]
            code2[m] = _nearest(R[m], C2[:TABLE[ORDER[lv]][1]])[0]
    Y = C1[code1] + (C2[code2] if not no_rvq2 else 0.0)

    # regions in vector order (most HF first), with code widths and bit bases
    regs = []
    bit = 0
    for lv in sorted(present, reverse=True):
        idx = np.where(lvv == lv)[0]
        b1 = int(np.log2(TABLE[ORDER[lv]][0]))
        b2 = 0 if no_rvq2 else int(np.log2(TABLE[ORDER[lv]][1]))
        regs.append(dict(lv=lv, v0=int(idx[0]), n=len(idx), b1=b1, b2=b2, bb=bit))
        bit += len(idx) * (b1 + b2)
    for r0, r1 in zip(regs, regs[1:]):
        assert r0['v0'] + r0['n'] == r1['v0']
    total_bytes = (bit + 7) // 8
    codes_bytes = bytearray(total_bytes + 4)
    for r in regs:
        wdt = r['b1'] + r['b2']
        for k in range(r['n']):
            i = r['v0'] + k
            val = (int(code1[i]) | (int(code2[i]) << r['b1'])) << ((r['bb'] + k * wdt) & 7)
            p = (r['bb'] + k * wdt) >> 3
            codes_bytes[p] |= val & 0xFF
            codes_bytes[p + 1] |= (val >> 8) & 0xFF
            codes_bytes[p + 2] |= (val >> 16) & 0xFF
            codes_bytes[p + 3] |= (val >> 24) & 0xFF
    codes_bytes = codes_bytes[:total_bytes]

    cb1 = np.zeros((K1max, vec_dim))
    cb1[:len(C1)] = C1
    cb_bytes = bytearray()
    for v in np.round(cb1 * 128.0).astype(np.int64).ravel():
        cb_bytes.append((int(v) + 256) & 0xFF)
    if K2max > 0:
        cb2 = np.zeros((K2max, vec_dim))
        cb2[:len(C2)] = C2
        for v in np.round(cb2 * 128.0).astype(np.int64).ravel():
            cb_bytes.append((int(v) + 256) & 0xFF)

    STATE['regions'] = regs
    STATE['no_rvq2'] = bool(no_rvq2)
    STATE['vectors'] = V
    STATE['decoded'] = Y
    STATE['codes'] = (code1, code2)

    def snr(a, b):
        return 10.0 * np.log10(np.mean(a ** 2) / (np.mean((a - b) ** 2) + 1e-12))

    log(f"  🎚 --bitrate-adaptive {floor}..{ORDER[top]}: tier by HF share (energy above 1/4 of each sample's band; "
        f"lo < {HF_EDGES[0]:.0%} <= med < {HF_EDGES[1]:.0%} <= hi < {HF_EDGES[2]:.0%} <= ultra), floor {floor}")
    for lv in sorted(present, reverse=True):
        smp = [f"{i}:{h:.0%}" for l2, i, s, raw, h in items if l2 == lv and raw is not None]
        m = lvv == lv
        b1, b2 = int(np.log2(TABLE[ORDER[lv]][0])), (0 if no_rvq2 else int(np.log2(TABLE[ORDER[lv]][1])))
        log(f"     {ORDER[lv]:>5} {b1 + b2} bits: {int(m.sum())} vectors, SNR {snr(V[m], Y[m]):.2f} dB, "
            f"smp {' '.join(smp) if smp else '-'}")
    log(f"  RVQ total SNR: {snr(V, Y):.2f} dB; codes {total_bytes:,} B, codebooks {len(cb_bytes):,} B "
        f"(nested {K1max}+{K2max} x {vec_dim})")
    bits_total = int(np.log2(K1max)) + (0 if no_rvq2 else int(np.log2(K2max)))
    return codes_bytes, cb_bytes, starts, total_samples, bits_total, sample_ds, K1max, K2max


def _sel(regs, f):
    e = f(regs[-1])
    for k in range(len(regs) - 2, -1, -1):
        e = f"vecIdx < {regs[k + 1]['v0']} ? {f(regs[k])} : ({e})"
    return e


def _bitpos(r):
    w = r['b1'] + r['b2']
    if r['bb'] == 0 and r['v0'] == 0:
        return f"vecIdx * {w}"
    return f"{r['bb']} + (vecIdx - {r['v0']}) * {w}"


def _select_lines(regs, no_rvq2, pos_name):
    b1 = _sel(regs, lambda r: str(r['b1']))
    if no_rvq2:
        b2 = "0"
    elif all(r['b2'] == r['b1'] - 1 for r in regs):
        b2 = "_b1 - 1"
    else:
        b2 = _sel(regs, lambda r: str(r['b2']))
    return (f"    int _b1 = {b1};\n"
            f"    int _b2 = {b2};\n"
            f"    int {pos_name} = {_sel(regs, _bitpos)};\n")


def _span(src, sig):
    """[start, end) of the function that begins with sig (balanced braces), or None."""
    a = src.find(sig)
    if a < 0 or src.find(sig, a + 1) >= 0:
        return None
    depth = 0
    for p in range(src.index('{', a), len(src)):
        if src[p] == '{':
            depth += 1
        elif src[p] == '}':
            depth -= 1
            if depth == 0:
                return a, p + 1
    return None


def patch_glsl(src):
    regs = STATE.get('regions')
    if not regs:
        return src
    log = STATE.get('log', print)
    no2 = STATE.get('no_rvq2', False)
    widths = "/".join(str(r['b1'] + r['b2']) for r in reversed(regs))
    gs = ("float getSample(int sampleIdx) {\n"
          "    if (sampleIdx < 0 || sampleIdx >= TOTAL_SAMPLES) return 0.0;\n"
          "    int vecIdx = sampleIdx / RVQ_VEC_DIM;\n"
          "    int lane   = sampleIdx - vecIdx * RVQ_VEC_DIM;\n"
          "    // --bitrate-adaptive: code width by vector range (most HF first), nested codebooks\n"
          + _select_lines(regs, no2, "_bp") +
          "    int _by = _bp >> 3;\n"
          "    int _sh = _bp & 7;\n"
          "    int _raw = (fetchCodesByte(_by) | (fetchCodesByte(_by+1)<<8) |\n"
          "                (fetchCodesByte(_by+2)<<16) | (fetchCodesByte(_by+3)<<24));\n"
          "    _raw = (_raw >> _sh) & ((1 << (_b1 + _b2)) - 1);\n"
          "    int code1 = _raw & ((1 << _b1) - 1);\n"
          "    int ub1 = fetchCodebookByte(code1 * RVQ_VEC_DIM + lane);\n"
          "    int s1  = ub1 < 128 ? ub1 : ub1 - 256;\n"
          "#ifdef RVQ_NO_STAGE2\n"
          "    return float(s1) / 128.0;\n"
          "#else\n"
          "    int code2 = (_raw >> _b1) & ((1 << _b2) - 1);\n"
          "    int ub2 = fetchCodebookByte(RVQ_CB2_BYTE + code2 * RVQ_VEC_DIM + lane);\n"
          "    int s2  = ub2 < 128 ? ub2 : ub2 - 256;\n"
          "    return float(s1 + s2) / 128.0;\n"
          "#endif\n"
          "}")
    rc = ("void _getRVQCodes(int vecIdx, out int code1, out int code2) {\n"
          + _select_lines(regs, no2, "bitPos") +
          "    int bytePos = bitPos >> 3;\n"
          "    int shift   = bitPos & 7;\n"
          "    int b0 = fetchCodesByte(bytePos);\n"
          "    int b1 = fetchCodesByte(bytePos + 1);\n"
          "    int b2 = fetchCodesByte(bytePos + 2);\n"
          "    int b3 = fetchCodesByte(bytePos + 3);\n"
          "    int combined = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);\n"
          "    int raw = (combined >> shift) & ((1 << (_b1 + _b2)) - 1);\n"
          "    code1 = raw & ((1 << _b1) - 1);\n"
          "#ifdef RVQ_NO_STAGE2\n"
          "    code2 = 0;\n"
          "#else\n"
          "    code2 = (raw >> _b1) & ((1 << _b2) - 1);\n"
          "#endif\n"
          "}")
    out = src
    sp = _span(out, "float getSample(int sampleIdx) {")
    if sp is None:
        raise RuntimeError("--bitrate-adaptive: getSample not found once in the decoder")
    out = out[:sp[0]] + gs + out[sp[1]:]
    sp = _span(out, "void _getRVQCodes(int vecIdx, out int code1, out int code2) {")
    if sp is not None:
        out = out[:sp[0]] + rc + out[sp[1]:]
    import re
    out = re.sub(r'^// \d+-bit codes packed LSB-first:[^\n]*',
                 f'// --bitrate-adaptive: {widths}-bit codes by vector range, LSB-first [code1][code2]',
                 out, count=1, flags=re.M)
    log(f"   ✓ --bitrate-adaptive: getSample decodes {len(regs)} code widths ({widths} bits)")
    return out
