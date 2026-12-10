# Final verdict: each food's evolved best law on FRESH worlds (never seen in search), S=1024, all 6 conditions incl. 'burst'/'base' never trained on,
# plus the same body with learning off (what the world structure gives for free), plus real cost (events, CPU seconds).
import json, time, glob, numpy as np; from common import *; import evo_unpack as U
rows = {}
for f in sorted(glob.glob('evo_*.jsonl')):
    name = f[4:-6]; L = [json.loads(l) for l in open(f)]
    if not L: continue
    G, TH, PH, fm = U.unpack(name, np.array(L[-1]['x'], float)); r = {}
    for plast in (1, 0):
        t0 = time.time(); out = {}
        for i, c in enumerate(F.CONDS):
            N, cue, gap, dec, bur, Tf = F.CONDS[c]
            R, Y, EV, TO = F.run_worlds(1024, 300_000_000 + 104729 * i, G, TH, PH, LUT, N, F.Q32(cue), F.Q32(.02), gap, dec, bur, 90, Tf, plast, np.zeros(3, np.int64), np.asarray(fm, np.int64))
            out[c] = F.score(R, Y, 30) + (int(EV.sum()),)
        r['on' if plast else 'off'] = out; r['sec_' + ('on' if plast else 'off')] = round(time.time() - t0, 1)
    on, off = r['on'], r['off']
    r['NEG'] = round(np.mean([v[0] for v in on.values()]), 3); r['POS'] = round(np.mean([v[1] for v in on.values()]), 3)
    r['NEG_learned'] = round(r['NEG'] - np.mean([v[0] for v in off.values()]), 3); r['POS_learned'] = round(r['POS'] - np.mean([v[1] for v in off.values()]), 3)
    rows[name] = r; print(f"{name:13s} NEG {r['NEG']:.3f} (learned {r['NEG_learned']:+.3f})  POS {r['POS']:.3f} (learned {r['POS_learned']:+.3f})  ",
                          ' | '.join(f'{c} {v[0]:.2f}/{v[1]:.2f}' for c, v in on.items()), f"{r['sec_on']}s", flush=True)
json.dump(rows, open('HOLDOUT_FOOD.json', 'w'), indent=1)
