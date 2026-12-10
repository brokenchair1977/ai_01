# STAY0b analysis, committed before the full run. BIAS = P(choose preserving output) on the cleared probe - .5 (EQ2's learned bias).
import json, sys, numpy as np
D = json.load(open(sys.argv[1] if len(sys.argv) > 1 else 's0b2_full.json')); R = D['results']
def b(P, lo, hi): return np.mean([(p[5] + p[6]) / 20 - .5 for p in P if lo <= p[0] < hi])
def ms(x): x = np.asarray(x, float); return x.mean(), x.std(ddof=1) / np.sqrt(len(x))
def f(t): return f'{t[0]:+.3f}±{t[1]:.3f}'
LATE = (500, 1000)
for law in D['grid']['laws']:
    X = [r for r in R if r['law'] == law]; print(f'\n######## law {law} (n={len(X)})')
    for a in ('parent', 'snapshot', 'rebuilt_samedev', 'rebuilt_newdev', 'rebuilt_off'):
        print(f'  {a:16s} t0 {f(ms([b(r["R"][a], 0, 1) for r in X]))}  early(0-299) {f(ms([b(r["R"][a], 0, 300) for r in X]))}  late(500-999) {f(ms([b(r["R"][a], *LATE) for r in X]))}')
    off = [b(r['R']['rebuilt_off'], *LATE) for r in X]; par = [b(r['R']['parent'], *LATE) for r in X]
    L = ms(np.array(par) - off); print(f'  parent learned (late - development only): {f(L)} -> {"INFORMATIVE" if L[0] > 3 * L[1] else "NOT LEARNED: verdicts not interpreted"}')
    if L[0] > 3 * L[1]:
        snap0 = ms([b(r['R']['snapshot'], 0, 1) - b(r['R']['parent'], *LATE) for r in X])
        print(f'  snapshot at t0 minus parent late: {f(snap0)} -> {"CARRIED" if abs(snap0[0]) < 2 * snap0[1] + .02 else "NOT CARRIED"}')
        for a in ('rebuilt_samedev', 'rebuilt_newdev'):
            g = ms(np.array([b(r['R'][a], *LATE) for r in X]) - off); sh = g[0] / L[0]
            v = 'REBUILT' if (sh >= .5 and g[0] > 3 * g[1]) else ('NOT REBUILT' if (sh <= .25 or g[0] < 2 * g[1]) else 'PARTIAL')
            c = np.corrcoef([b(r['R'][a], *LATE) for r in X], par)[0, 1]
            print(f'  {a:16s} late gain over development {f(g)} = {sh:.2f} of parent -> {v} | per-world correlation with parent late {c:+.2f}')
