#!/usr/bin/env python3
"""fm_table.py MODULE.it OUT.pkl [--ddsp] — every sample through the --modal tiers as mod_player's pre-pass runs them
(cycle / partial / source-filter / FM, the inharmonic sf guard, the size-aware tier rule, the percussive one-shot guard);
prints one row per sample and pickles {index: (sample, records, winner)} for the A/B renders."""
import pickle
import sys
import time

import os  # noqa: E402
sys.path[:0] = [os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')), os.path.dirname(os.path.abspath(__file__))]  # the package's mod2glsl/ + this folder
import numpy as np  # noqa: E402
import modal_bake as mb  # noqa: E402
import sf_bake as sfb  # noqa: E402
import fm_bake as fb  # noqa: E402
import it_samples as its  # noqa: E402

sfb.DDSP = '--ddsp' in sys.argv
THRESH = 0.35


def tiers(s):
    x = s['data']
    ls, ll = s['loop_start'], s['loop_len']
    out = {'modal': None, 'sf': None, 'fm': None}
    if len(x) == 0:
        return out, None
    cyc = None
    if len(x) < 1024 and ll > 2 and ls + ll >= len(x) - 1:
        try:
            cyc = mb.fit_cycle(x, loop_start=ls, loop_len=ll)
        except Exception:
            cyc = None
    try:
        mr = cyc if cyc is not None else mb.fit_sample(x, thresh=THRESH, loop_start=ls, loop_len=ll)
    except Exception:
        mr = None
    out['modal'] = mr
    sfr = None
    if cyc is None:
        try:
            sfr = sfb.fit_sf(x, loop_start=ls, loop_len=ll)
        except Exception as e:
            print('   sf failed', e)
    if sfr is not None and not sfr.get('notes') and not sfr.get('mode2') and float(sfr.get('harmonicity', 1.0)) < THRESH:
        sfr = None
    out['sf'] = sfr
    cur = mr
    if sfr is not None and (cur is None or sfr['fit_snr'] >= cur['fit_snr'] - sfb.TOL_VS_MODAL):
        cur = sfr
    fmr = None
    if cyc is None:
        try:
            fmr = fb.fit_fm(x, loop_start=ls, loop_len=ll, rate=s['c5_speed'])
        except Exception as e:
            print('   fm failed', e)
    out['fm'] = fmr
    if fmr is not None:
        tol = fb.TOL_VS_SF if (cur is not None and cur.get('kind') == 'sf') else fb.TOL_VS_MODAL
        if cur is None or fmr['fit_snr'] >= cur['fit_snr'] - tol:
            cur = fmr
    if cur is not None and cur.get('mode') != 'cycle' and ll <= 2:
        ax = np.abs(np.asarray(x, float))
        cum = np.cumsum(ax * ax)
        t50 = float(np.searchsorted(cum, 0.5 * cum[-1])) / max(1, len(ax))
        if t50 < 0.25 and float(cur.get('fit_snr', 0.0)) < 8.0:
            cur = None
    return out, cur


S = its.read_it_samples(sys.argv[1])
res = {}
cnt = {'modal': 0, 'sf': 0, 'fm': 0, 'pcm': 0}
t00 = time.time()
print('smp  name                     len   loop  modal    sf      fm      fm preset              -> tier')
for i, s in enumerate(S):
    t0 = time.time()
    out, cur = tiers(s)
    sn = lambda r: ('%5.1f' % r['fit_snr']) if r is not None else '   - '
    tier = 'pcm' if cur is None else ('fm' if cur.get('kind') == 'fm' else ('sf' if cur.get('kind') == 'sf' else 'modal'))
    cnt[tier] += 1
    res[i] = (s, out, tier)
    print('%3d  %-22s %6d %5s  %s   %s   %s   %-22s -> %-5s %.0fs' % (
        i + 1, s['name'][:22], len(s['data']), 'L' if s['loop_len'] > 2 else '-', sn(out['modal']), sn(out['sf']), sn(out['fm']),
        (out['fm']['preset'][:22] if out['fm'] else ''), tier, time.time() - t0), flush=True)
pickle.dump(res, open(sys.argv[2], 'wb'))
print('tiers:', cnt, 'ddsp' if sfb.DDSP else 'no ddsp', '%.0f s' % (time.time() - t00))
