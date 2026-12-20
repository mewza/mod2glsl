#!/usr/bin/env python3
"""ddsp_refine.py — differentiable-DSP refinement of a sf_bake source-filter record (George Yohng's suggestion via
the user, 2026-09-12: "differentiable oscillators with backpropagation").

The shader's sfSample() is a closed-form stateless synth: up to 3 oscillator stacks (ratio, level, waveform) x analytic
resonant filter sweep x 12-knot envelope, optional pitch LFO. This module mirrors sf_bake.resynth_sf in PyTorch with
every CONTINUOUS knob learnable (stack ratios/levels, filter Q / fc0 / fc1 / sweep rate, envelope knots and scale, drive,
LFO rate / depth / phase, f0 fine-tune) and minimises a multi-scale spectral loss against the original sample:
  L1 of log-magnitude and of normalised magnitude STFTs at 2048 / 512 / 128, a whole-signal long window (resolves
  detuned pairs, blind to beat phase) and a 64-band mel term (perceptual frequency weighting).
Discrete choices (waveforms, filter type, cascade mode) come from sf_bake's grid winner and stay fixed. The result is
written back into the SAME record format (knots re-quantised to the shader's cbrt bytes), so resynth_sf / the GLSL
emitter play it unchanged. A perceptual embedding term (PANNs / CLAP frame embeddings, the FAD family) can be added
as another loss term later; it needs model weights that are not on this machine."""
import math, os, sys, pickle, subprocess, tempfile, numpy as np
import sf_bake as sfb
torch = None; _DEV = None; AVAILABLE = False

def _load_torch():
    """Import torch lazily — ONLY inside the worker process. torch's OpenMP runtime plus scikit-learn's
    (the VQ encoder's KMeans) in ONE process segfaults on macOS/Anaconda (ice frontier build, 2026-09-12,
    rc 139 at 'RVQ Stage 1: K=128'), so the build process never imports torch: see refine_isolated()."""
    global torch, _DEV, AVAILABLE
    if torch is not None: return True
    try:
        import torch as _t
        torch = _t; _DEV = _t.device('mps') if _t.backends.mps.is_available() else _t.device('cpu'); AVAILABLE = True
    except Exception:
        AVAILABLE = False
    return AVAILABLE

def refine_isolated(rec, x, sr=None, iters=250, timeout=600):
    """Run refine() in a CHILD python (same interpreter) so torch never loads into the caller. Returns (rec, info)."""
    try:
        import importlib.util
        if importlib.util.find_spec('torch') is None: return rec, None
        with tempfile.TemporaryDirectory(prefix='ddsp_') as td:
            fin, fout = os.path.join(td, 'in.pkl'), os.path.join(td, 'out.pkl')
            with open(fin, 'wb') as f: pickle.dump(dict(rec=rec, x=np.asarray(x, float), sr=sr, iters=iters), f)
            p = subprocess.run([sys.executable, os.path.abspath(__file__), '--worker', fin, fout],
                               capture_output=True, text=True, timeout=timeout, cwd=os.path.dirname(os.path.abspath(__file__)))
            if not os.path.exists(fout):
                print(f"   \u26a0\ufe0f  ddsp worker failed (rc {p.returncode}): {(p.stderr or p.stdout).strip().splitlines()[-1][:160] if (p.stderr or p.stdout).strip() else 'no output'}")
                return rec, None
            with open(fout, 'rb') as f: out = pickle.load(f)
        return out['rec'], out['info']
    except Exception as e:
        print(f"   \u26a0\ufe0f  ddsp isolated refine skipped ({e})")
        return rec, None

MAXN = sfb.MAXN

def _mel_fb(n_fft, sr, n_mels=64, fmin=30.0):
    fmax = sr / 2; m = lambda f: 2595.0 * np.log10(1.0 + f / 700.0); im = lambda x: 700.0 * (10 ** (x / 2595.0) - 1.0)
    pts = im(np.linspace(m(fmin), m(fmax), n_mels + 2)); bins = np.fft.rfftfreq(n_fft, 1.0 / sr); fb = np.zeros((n_mels, len(bins)))
    for i in range(n_mels):
        lo, c, hi = pts[i], pts[i + 1], pts[i + 2]
        fb[i] = np.clip(np.minimum((bins - lo) / max(c - lo, 1e-9), (hi - bins) / max(hi - c, 1e-9)), 0, 1)
    return fb

def _stack_partials(rec):
    """fixed structure of the additive stacks: list of (stack index, harmonic n, waveform amp) — modes 0 and 3."""
    out = []
    stacks = [(1.0, 1.0, rec['osc'])] + [tuple(nn) if len(nn) > 2 else (nn[0], nn[1], rec['osc']) for nn in rec['notes']]
    for j, (ratio, lvl, osc) in enumerate(stacks):
        for n in range(1, MAXN + 1):
            if rec['f0_cps'] * ratio * n > 0.49: break
            a = sfb._src_amp(osc, n)
            if a < 1e-4: continue
            out.append((j, n, a))
    return stacks, out

def refine(rec, x, sr=None, iters=250, lr=0.02, verbose=False):
    """rec: sf_bake record (mode2 0 or 3). x: original sample (int8 range or float). Returns (new_rec, info) or (rec, None).
    In-process use imports torch here; builds must go through refine_isolated()."""
    if not _load_torch() or rec.get('mode2', 0) not in (0, 3): return rec, None
    sr = sr or sfb.SR; x = np.asarray(x, float); n = len(x); xn = x / (np.abs(x).max() + 1e-9)
    stacks, parts = _stack_partials(rec)
    if not parts or n < 512: return rec, None
    dev = _DEV; T = torch.float32
    P = torch.arange(n, dtype=T, device=dev)
    # ── fixed structure tensors
    sidx = torch.tensor([p[0] for p in parts], device=dev); harm = torch.tensor([p[1] for p in parts], dtype=T, device=dev)
    wamp = torch.tensor([p[2] for p in parts], dtype=T, device=dev)
    # ── learnable knobs (unconstrained parameterisation)
    f0 = torch.tensor(math.log(rec['f0_cps']), dtype=T, device=dev, requires_grad=True)             # f0 fine-tune (log)
    lratio = torch.tensor([math.log(s[0]) for s in stacks], dtype=T, device=dev, requires_grad=True)   # stack ratios (log)
    llvl = torch.tensor([math.log(max(s[1], 1e-3)) for s in stacks], dtype=T, device=dev, requires_grad=True)
    lQ = torch.tensor(math.log(rec['Q']), dtype=T, device=dev, requires_grad=True)
    lfc0 = torch.tensor(math.log(max(rec['fc0_cps'], 1e-4)), dtype=T, device=dev, requires_grad=True)
    lfc1 = torch.tensor(math.log(max(rec['fc1_cps'], 1e-4)), dtype=T, device=dev, requires_grad=True)
    lktau = torch.tensor(math.log(max(rec['ktau'], 1e-9)), dtype=T, device=dev, requires_grad=True)
    w = rec['env_words']; kb = np.array([((int(w[j >> 2]) >> (8 * (j & 3))) & 255) for j in range(sfb.NK)]) / 255.0
    knots = torch.tensor(np.log(np.clip(kb, 0.02, 0.98) / (1 - np.clip(kb, 0.02, 0.98))), dtype=T, device=dev, requires_grad=True)  # logit
    lenv = torch.tensor(math.log(max(rec['env_scale'], 1e-6)), dtype=T, device=dev, requires_grad=True)
    drv = torch.tensor(math.log(max(rec['drive'] - 1.0, 1e-3)) if rec['drive'] > 1.0 else -9.0, dtype=T, device=dev, requires_grad=True)
    use_drive = rec['drive'] > 1.0
    mode3 = rec.get('mode2', 0) == 3
    lrate = torch.tensor(math.log(max(rec.get('r2', 1e-6), 1e-9)), dtype=T, device=dev, requires_grad=True)
    ldep = torch.tensor(math.log(max(rec.get('fmI', 1e-4), 1e-6)), dtype=T, device=dev, requires_grad=True)
    lph = torch.tensor(float(rec.get('lfo_phase', 0.0)), dtype=T, device=dev, requires_grad=True)
    params = [f0, lratio, llvl, lQ, lfc0, lfc1, lktau, knots, lenv] + ([drv] if use_drive else []) + ([lrate, ldep, lph] if mode3 else [])
    groups = [dict(params=[lratio], lr=lr * 0.1), dict(params=[llvl, lQ, lfc0, lfc1, lktau, lenv], lr=lr), dict(params=[knots], lr=lr * 2.5)]
    if use_drive: groups.append(dict(params=[drv], lr=lr))
    if mode3: groups.append(dict(params=[lrate], lr=lr * 0.2)); groups.append(dict(params=[ldep, lph], lr=lr))
    f0.requires_grad_(False)                                      # f0 comes from the analysis; Adam would wander 2 %/step
    lratio0 = lratio.detach().clone()
    # ── envelope grid (kt0, kK2 fixed, as in the shader)
    te = P * rec['rate_scale']; u = torch.clamp(torch.log2(torch.clamp(te, min=rec['kt0']) / rec['kt0']) * rec['kK2'], 0.0, 11.0)
    j0 = torch.clamp(u, max=10.0).long(); fw = u - j0.to(T); fw = fw * fw * (3.0 - 2.0 * fw)
    filt = rec['filt']
    def synth():
        b = torch.sigmoid(knots); env = (b[j0] ** 3 * (1.0 - fw) + b[j0 + 1] ** 3 * fw) * torch.exp(lenv)
        F0 = torch.exp(f0); ratios = torch.exp(lratio); lvls = torch.exp(llvl)
        f = F0 * ratios[sidx] * harm                                   # (K,) cycles/sample
        amp = wamp * lvls[sidx]
        fc = torch.exp(lfc1) + (torch.exp(lfc0) - torch.exp(lfc1)) * torch.exp(-P * torch.exp(lktau))   # (n,)
        r = f[:, None] / fc[None, :]; Q = torch.exp(lQ)
        if filt == 'NONE': H = torch.ones_like(r)
        else:
            d = torch.rsqrt((1 - r * r) ** 2 + (r * r) / (Q * Q) + 1e-12)
            H = d if filt == 'LP2' else d * d if filt == 'LP4' else (r / Q) * d if filt == 'BP2' else r * r * d
        ph = 2.0 * math.pi * f[:, None] * P[None, :]
        if mode3:
            rate = torch.exp(lrate); lfo = torch.cos(2.0 * math.pi * rate * P + lph) - torch.cos(lph)
            ph = ph - (f[:, None] * torch.exp(ldep) / rate) * lfo[None, :]
        y = (amp[:, None] * H * torch.sin(ph)).sum(0) * env
        if use_drive:
            D = 1.0 + torch.nn.functional.softplus(drv); y = torch.tanh(D * y) / torch.tanh(D)
        return y
    # ── loss: multi-scale spectral + long window + mel
    X = torch.tensor(xn, dtype=T, device=dev)
    wins = [(2048, 512), (512, 128), (128, 32)]
    hann = {nf: torch.hann_window(nf, device=dev) for nf, _ in wins}
    mel = torch.tensor(_mel_fb(2048, sr), dtype=T, device=dev)
    def spec(z, nf, hop): return torch.stft(z, nf, hop, window=hann[nf], return_complex=True).abs()
    def norm(z): return z / (torch.sqrt((z * z).mean()) + 1e-9)
    Xs = {nf: spec(norm(X), nf, hop) for nf, hop in wins}
    nl = min(n, 1 << 16); wl = torch.hann_window(nl, device=dev); XL = torch.fft.rfft(norm(X)[:nl] * wl).abs()
    XM = mel @ Xs[2048]
    XLn = (XL ** 2).sum(); Xsn = {nf: (Xs[nf] ** 2).sum() for nf, _ in wins}; XMf = 1e-2 * XM.max()
    def loss_fn(y):
        y = norm(y); L = 0.0
        for nf, hop in wins:
            Y = spec(y, nf, hop); L = L + ((Y - Xs[nf]) ** 2).sum() / Xsn[nf]          # = 10^(-SNR/10) of the frame metric
        YL = torch.fft.rfft(y[:nl] * wl).abs(); L = L + 0.5 * ((YL - XL) ** 2).sum() / XLn   # long window: detuned pairs
        YM = mel @ spec(y, 2048, 512); L = L + 0.3 * (torch.log(YM + XMf) - torch.log(XM + XMf)).abs().mean()   # perceptual shaping, floored
        return L
    opt = torch.optim.Adam(groups)
    best = (float('inf'), None)
    for it in range(iters):
        opt.zero_grad(); y = synth(); L = loss_fn(y)
        if not torch.isfinite(L): break
        L.backward(); opt.step()
        with torch.no_grad():
            lratio[0] = 0.0; llvl[0] = 0.0
            lratio.copy_(torch.minimum(torch.maximum(lratio, lratio0 - 0.03), lratio0 + 0.03))
            lQ.clamp_(math.log(0.5), math.log(sfb.Q_MAX)); lfc0.clamp_(math.log(20.0 / sr), math.log(0.49)); lfc1.clamp_(math.log(20.0 / sr), math.log(0.49))
        if L.item() < best[0]: best = (L.item(), [p.detach().clone() for p in params])
        if verbose and it % 50 == 0: print(f"    it {it:3d} loss {L.item():.4f}")
    if best[1] is None: return rec, None
    with torch.no_grad():
        for p, v in zip(params, best[1]): p.copy_(v)
        b = torch.sigmoid(knots).cpu().numpy(); F0 = float(torch.exp(f0)); ratios = torch.exp(lratio).cpu().numpy(); lvls = torch.exp(llvl).cpu().numpy()
        new = dict(rec); new['f0_cps'] = F0; new['Q'] = float(torch.exp(lQ)); new['fc0_cps'] = float(torch.exp(lfc0)); new['fc1_cps'] = float(torch.exp(lfc1))
        new['ktau'] = float(torch.exp(lktau)); new['env_scale'] = float(torch.exp(lenv))
        esc, words = sfb._compand1(b ** 3 * 0 + b)   # knots stored as bytes of b (shader cubes them): compand1 takes the VALUE grid kv with cbrt -> we pass b^3 so cbrt gives b
        esc, words = sfb._compand1(b ** 3); new['env_words'] = words; new['env_scale'] = float(torch.exp(lenv)) * esc
        new['notes'] = [(float(ratios[j] / ratios[0]), float(lvls[j] / lvls[0]), stacks[j][2]) for j in range(1, len(stacks))]
        new['f0_cps'] = F0 * float(ratios[0]); new['env_scale'] *= float(lvls[0])
        if use_drive: new['drive'] = float(1.0 + torch.nn.functional.softplus(drv))
        if mode3: new['r2'] = float(torch.exp(lrate)); new['fmI'] = float(torch.exp(ldep)); new['lfo_phase'] = float(lph)
    # level calibration + score with the numpy twin (the shader-exact path)
    xp = x / 128.0 if np.abs(x).max() > 2.0 else x; rms_t = float(np.sqrt(np.mean(xp * xp))); rms_n = float(np.sqrt(np.mean(xn * xn)))
    y = sfb.resynth_sf(new, n); ry = float(np.sqrt(np.mean(y * y))) + 1e-9
    if new['drive'] > 1.0: new['out_scale'] = rms_t / ry
    else: new['env_scale'] *= rms_t / ry
    y = sfb.resynth_sf(new, n); ry = float(np.sqrt(np.mean(y * y))) + 1e-9
    sfb._sf_score(new, xn, y * (rms_n / ry))
    new['nP'] = len(sfb._partials(new['f0_cps'], new['notes'], new['osc'], 0, new.get('r2', 0.0), new.get('fmI', 0.0)))
    return new, dict(loss=best[0], iters=iters)


if __name__ == '__main__' and len(sys.argv) >= 4 and sys.argv[1] == '--worker':
    with open(sys.argv[2], 'rb') as f: job = pickle.load(f)
    rec, info = refine(job['rec'], job['x'], job.get('sr'), iters=job.get('iters', 250))
    with open(sys.argv[3], 'wb') as f: pickle.dump(dict(rec=rec, info=info), f)
