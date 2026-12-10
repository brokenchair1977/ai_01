# EQ3 analysis. Written and committed BEFORE the full run (rules in PROTOCOL_EQ3.md). Paired over worlds. python eq3_analyse.py eq3_full.json
import json, sys, numpy as np
D = json.load(open(sys.argv[1] if len(sys.argv) > 1 else 'eq3_full.json')); R = D['results']
PH = {'pre_late': (500, 1000), 'post_early': (1000, 1300), 'post_late': (1500, 2000)}
def pp(P, lo, hi, which):                      # P(choose the currently-preserving output) on probe type which (0 cur, 1 cleared, 2 cleared+dth)
    rows = [p for p in P if lo <= p[0] < hi]; o = 1 + 4 * which
    return np.mean([(p[o] + p[o + 1]) / 20 for p in rows])
def ms(x): x = np.asarray(x, float); return x.mean(), x.std(ddof=1) / np.sqrt(len(x))
def f(m, se): return f'{m:+.3f}±{se:.3f}'
V = {}
for law in D['grid']['laws']:
    print(f'\n######## law {law}')
    Dd = {}
    for arm in D['grid']['timing']:
        X = [r for r in R if r['law'] == law and r['arm'] == arm]; conds = list(X[0]['R'].keys())
        print(f'\n== arm {arm} (n={len(X)} worlds) ==')
        for ph, (lo, hi) in PH.items():
            row = {c: np.array([[pp(r['R'][c]['probes'], lo, hi, w) for w in range(3)] for r in X]) for c in conds}
            print(f'  {ph:10s} ' + ' | '.join(f'{c} cur {row[c][:,0].mean():.3f} clr {row[c][:,1].mean():.3f}' for c in conds))
            if ph == 'pre_late':
                Dd[arm] = row['master'][:, 1] - row['yoked'][:, 1]
                V[(law, arm)] = {c: ms(row[c][:, 1] - .5) for c in conds}
                print(f'  PRIMARY D = master-yoked (cleared, pre_late): {f(*ms(Dd[arm]))}   master-learn_off: {f(*ms(row["master"][:,1]-row["learn_off"][:,1]))}')
        for c in ('master', 'yoked', 'learn_off'):
            t = np.mean([np.mean([b['ties'] for b in r['R'][c]['blocks']]) for r in X])
            print(f'  gate {c}: ties {t:.3f}' + ('' if c == 'master' else f'  |P-.5| pre_late {abs(V[(law, arm)][c][0]):.3f} (gate <.05)'))
        for m in ('pres', 'erase'):                  # R5 diagnostic + R2 pre-delivery logs, master, trials 0-999
            B = [b for r in X for b in r['R']['master']['blocks'] if b['b'] < 1000 and b['dw_' + m] is not None]
            if not B: continue
            n = np.array([b['n_' + m] for b in B], float); dw = np.average([b['dw_' + m] for b in B], axis=0, weights=n); x = np.average([b['x_' + m] for b in B], axis=0, weights=n)
            print(f'  master {m:5s} (n trials {int(n.sum())}): dw chosen-unchosen D/C/G/P/R ' + ' '.join(f'{v:+.4f}' for v in dw))
            print(f'      pre-delivery @pstart: E ch {x[0]/65536:.3f} un {x[1]/65536:.3f} | ybar ch {x[6]/65536:.4f} un {x[7]/65536:.4f} | fresh out spikes 35..pstart ch {x[8]:.3f} un {x[9]:.3f} | out spikes t>=25 ch {x[2]:.2f} un {x[3]:.2f}')
        Bf = V[(law, arm)]['master']
        for c in conds:
            if c.startswith('only_') or c == 'ez25':
                b = V[(law, arm)][c]; carry = np.sign(b[0]) == np.sign(Bf[0]) and abs(b[0]) >= .5 * abs(Bf[0]) and abs(b[0]) > 3 * b[1]
                tag = ('CARRIES' if carry else 'no') if c != 'ez25' else ('E NEEDED' if abs(b[0]) < .25 * abs(Bf[0]) else ('E NOT NEEDED' if abs(b[0] - Bf[0]) < 2 * np.hypot(b[1], Bf[1]) else 'partial'))
                print(f'  R3/R4 {c:8s} B {f(*b)} vs full {f(*Bf)} -> {tag}')
    de, dl, dn = Dd['early'], Dd['late'], Dd['none']; g = de.mean() - dn.mean(); dd = ms(de - dl)
    if abs(dl.mean() - dn.mean()) <= .5 * abs(g) and abs(dd[0]) > 3 * dd[1]: v = 'TIMING MATTERS (late moves to no-perturbation)'
    elif abs(dd[0]) < 2 * dd[1] and abs(dd[0]) < .25 * abs(g): v = 'TIMING IRRELEVANT'
    else: v = 'PARTIAL'
    print(f'\n  R1 {law}: D none {f(*ms(dn))} early {f(*ms(de))} late {f(*ms(dl))} | early-late {f(*dd)} -> {v}')
