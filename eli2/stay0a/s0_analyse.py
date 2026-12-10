# STAY0a analysis: committed with the protocol BEFORE the full run. python s0_analyse.py s0_full.json
import json, sys, numpy as np
D = json.load(open(sys.argv[1] if len(sys.argv) > 1 else 's0_full.json')); R = D['results']
PRE, POST = (500, 1000), (1500, 2000)
def dec(r, a, w): return np.mean([b['decod'] for b in r['R'][a]['blocks'] if w[0] <= b['b'] < w[1]])
def resp(r, a, w):        # output context responsiveness, current-state probe: |#pres-choices ctx0 - ctx1| / 10
    return np.mean([abs(p[1] - p[2]) / 10 for p in r['R'][a]['probes'] if w[0] <= p[0] < w[1]])
def resp0(r, a): return np.mean([abs(p[1] - p[2]) / 10 for p in r['R'][a]['probes'] if p[0] == 0])
def bias(r, a, w):        # learned consequence bias (EQ2): P(choose the preserving output) on the CLEARED probe, minus .5, signed
    return np.mean([(p[5] + p[6]) / 20 - .5 for p in r['R'][a]['probes'] if w[0] <= p[0] < w[1]])
def bias0(r, a): return np.mean([(p[5] + p[6]) / 20 - .5 for p in r['R'][a]['probes'] if p[0] == 0])
def ms(x): x = np.asarray(x, float); return x.mean(), x.std(ddof=1) / np.sqrt(len(x))
def f(t): return f'{t[0]:+.3f}±{t[1]:.3f}'
for law in D['grid']['laws']:
    X = [r for r in R if r['law'] == law]; print(f'\n######## law {law}  (n={len(X)} worlds; cells lost by lesion: {np.mean([r["R"]["lesion"]["lost"] for r in X]):.0f}/600)')
    for nm, M in (('DEC layer held-context decodability (t15-29, after the cue)', dec), ('RESP output context responsiveness', resp),
                  ('BIAS learned consequence bias (cleared probe, P(pres) - .5)', bias)):
        print(f'\n== {nm}')
        for a in D['grid']['arms']:
            print(f'  {a:20s} pre {np.mean([M(r, a, PRE) for r in X]):.3f}  post {np.mean([M(r, a, POST) for r in X]):.3f}')
        info = True
        if M is resp:
            d = ms([resp(r, 'intact', PRE) - resp0(r, 'intact') for r in X]); info = d[0] > 3 * d[1]
            print(f'  informative? intact pre minus newborn {f(d)} -> {"YES" if info else "NO (floor: RESP verdicts not interpreted)"}')
        sg = 1.0
        if M is bias:             # use the learned direction: flip sign per law so 'more learned' is positive; informative if learned > 3 SE
            d = ms([bias(r, 'intact', PRE) - bias0(r, 'intact') for r in X]); sg = 1.0 if d[0] >= 0 else -1.0; info = abs(d[0]) > 3 * d[1]
            print(f'  informative? intact pre minus newborn {f(d)} -> {"YES" if info else "NO (not learned: BIAS verdicts not interpreted)"}  (sign used {sg:+.0f})')
            M = (lambda MM, g: (lambda r, a, w: g * MM(r, a, w)))(bias, sg)
        if M is dec and min(np.mean([M(r, a, POST) for r in X]) for a in D['grid']['arms']) > .97:
            info = False; print('  CEILING: every arm > .97 POST, DEC verdicts not interpreted')
        fz = ms([M(r, 'intact', POST) - M(r, 'intact_frozen', POST) for r in X]); print(f'  freezing alone (intact - intact_frozen, post): {f(fz)}')
        for S in ('lesion', 'brown', 'lesion_brown'):
            hurt = ms([M(r, 'intact_frozen', POST) - M(r, S + '_frozen', POST) for r in X])
            rep = ms([M(r, S, POST) - M(r, S + '_frozen', POST) for r in X])
            resid = ms([M(r, 'intact', POST) - M(r, S, POST) for r in X])
            if hurt[0] < 2 * hurt[1]: v = 'RETAINED (stressor does not hurt even without repair)'
            else:
                rr = rep[0] / hurt[0]
                v = 'REPAIRS' if (rr >= .5 and rep[0] > 3 * rep[1]) else ('NO REPAIR' if (rr <= .25 or rep[0] < 2 * rep[1]) else 'PARTIAL')
                v += f' (recovered share {rr:.2f})'
            print(f'  {S:13s} hurt {f(hurt)} | repair gain {f(rep)} | residual vs intact {f(resid)} -> {v if info else "not interpreted"}')
