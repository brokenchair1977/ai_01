# EQ1 analysis (written while the run was going, before any result was seen). Paired over worlds.
import json, sys, numpy as np
D = json.load(open(sys.argv[1] if len(sys.argv) > 1 else 'eq_full.json')); R = D['results']
PH = {'pre_late': (500, 1000), 'post_early': (1000, 1300), 'post_late': (1500, 2000)}
def probe_p(P, lo, hi, which):          # which 0 current, 1 cleared, 2 cleared+dth
    rows = [p for p in P if lo <= p[0] < hi]; o = 1 + 4 * which
    return np.mean([(p[o] + p[o + 1]) / 20 for p in rows]), np.mean([(p[o + 2] + p[o + 3]) / 20 for p in rows])
def blk(B, lo, hi, k): return np.mean([b[k] for b in B if lo <= b['b'] < hi])
out = {}
for law in D['grid']['laws']:
    for pert in D['grid']['pert']:
        X = [r for r in R if r['law'] == law and r['pert'] == pert]
        print(f'\n=== law {law}, perturbation {"present" if pert else "absent"}, n={len(X)} worlds ===')
        for ph, (lo, hi) in PH.items():
            line = f'{ph:10s}'
            vals = {}
            for c in ('master', 'yoked', 'learn_off'):
                v = np.array([[probe_p(r['R'][c]['probes'], lo, hi, w)[0] for w in range(3)] for r in X]); vals[c] = v
                own = np.mean([blk(r['R'][c]['blocks'], lo, hi, 'preserve') for r in X])
                line += f' | {c}: P(pres) cur {v[:,0].mean():.3f} clr {v[:,1].mean():.3f} clr+dth {v[:,2].mean():.3f} own-trials {own:.3f}'
            print(line)
            for c in ('yoked', 'learn_off'):
                d = vals['master'] - vals[c]
                print(f'{"":10s}   master-{c}: cur {d[:,0].mean():+.3f}±{d[:,0].std(ddof=1)/np.sqrt(len(d)):.3f}  clr {d[:,1].mean():+.3f}±{d[:,1].std(ddof=1)/np.sqrt(len(d)):.3f}  clr+dth {d[:,2].mean():+.3f}±{d[:,2].std(ddof=1)/np.sqrt(len(d)):.3f}')
        for c in ('master', 'yoked', 'learn_off'):
            ties = np.mean([np.mean([b['ties'] for b in r['R'][c]['blocks']]) for r in X])
            dec = [np.mean([blk(r['R'][c]['blocks'], lo, hi, 'decod') for r in X]) for lo, hi in PH.values()]
            ev = np.mean([np.mean([b['ev'] for b in r['R'][c]['blocks']]) for r in X]); w = np.mean([np.mean(r['R'][c]['wmean']) for r in X])
            ptie = np.mean([np.mean([(p[3] + p[4]) / 20 for p in r['R'][c]['probes']]) for r in X])
            print(f'  {c:9s} ties(life) {ties:.3f} ties(probe cur) {ptie:.3f} | context decod pre_late/post_early/post_late {dec[0]:.2f}/{dec[1]:.2f}/{dec[2]:.2f} | work t25-59 {ev:.0f} | w mean {w:.4f}')
