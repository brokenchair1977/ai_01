# iPad neuron bench N1: the plateau (S5 persistence) in the INTEGER neuron. Grid fixed in advance (committed before any run).
# Genes swept: gpl (plateau feedback strength; 0 = exact OFF value), ap (plateau decay per tick), kih (inhibitory wipe rate).
# gti (tile inhibition) stays at the genome value. Everything else = genome.npz (E0 reference law).
# Phase 1 (grid): S=256 worlds per condition, seeds 96_000_000 + 104729*i (NOT the 93M seeds used for the published E0 table).
# Phase 2 (fresh re-score): baseline + top 3 by phase-1 score, S=1024, seeds 97_000_000 + 104729*i, rows:
#   plast on | plast OFF (learning-off row; must be ~0 NEG) | TH[7]=0 (v0.4 drift-fix candidate) for each.
# Score per row = mean over the 6 conditions of (NEG + POS)/2 pass fraction. The gap45 row (what the plateau is for) is reported too.
# Usage: python plateau_grid.py phase1 | phase2     (writes JSON next to this file)
import sys, os, json, time, itertools
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ELI2 = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, ELI2); os.chdir(ELI2)
import eli2_body as B

GPL = [0.0, 0.5, 1.0, 1.5]            # genome: .9998
AP = [0.90, 0.95, 0.98, 0.995]        # genome: .95
KIH = [0.75, 1.5, 3.0]                # genome: 1.5
Q16 = lambda v: int(round(v * 65536))
IDX = dict(gpl=18, ap=19, kih=20)


def bench(G, TH, PH, LUT, S, seed0, plast=1):
    out = {}
    for i, (name, (N, cue, gap, dec, bur, Tf)) in enumerate(B.CONDS.items()):
        R, Y, EV, TO = B.run_worlds(S, seed0 + 104729 * i, G, TH, PH, LUT, N, B.Q32(cue), B.Q32(.02), gap, dec, bur, 90, Tf, plast)
        out[name] = B.score(R, Y, 30)
    out['score'] = round(float(np.mean([(a + b) / 2 for a, b in out.values()])), 4)
    return out


def variant(G0, gpl, ap, kih):
    G = G0.copy(); G[IDX['gpl']] = Q16(gpl); G[IDX['ap']] = Q16(ap); G[IDX['kih']] = Q16(kih); return G


if __name__ == '__main__':
    G0, TH0, PH, LUT = B.load()
    phase = sys.argv[1]
    if phase == 'phase1':
        res = []
        base = bench(G0, TH0, PH, LUT, 256, 96_000_000); res.append(dict(gpl='genome', ap='genome', kih='genome', **base))
        print('baseline', json.dumps(base), flush=True)
        for gpl, ap, kih in itertools.product(GPL, AP, KIH):
            t = time.time(); o = bench(variant(G0, gpl, ap, kih), TH0, PH, LUT, 256, 96_000_000)
            res.append(dict(gpl=gpl, ap=ap, kih=kih, **o)); print(gpl, ap, kih, json.dumps(o), round(time.time() - t, 1), flush=True)
            json.dump(res, open(os.path.join(HERE, 'plateau_phase1.json'), 'w'), indent=0)
    elif phase == 'phase2':
        res = json.load(open(os.path.join(HERE, 'plateau_phase1.json')))
        top = sorted(res[1:], key=lambda r: -r['score'])[:3]
        cands = [('baseline', G0)] + [(f"gpl{r['gpl']}_ap{r['ap']}_kih{r['kih']}", variant(G0, r['gpl'], r['ap'], r['kih'])) for r in top]
        TH7 = TH0.copy(); TH7[7] = 0
        out = {}
        for name, G in cands:
            out[name] = dict(on=bench(G, TH0, PH, LUT, 1024, 97_000_000), off=bench(G, TH0, PH, LUT, 1024, 97_000_000, plast=0),
                             th7_0=bench(G, TH7, PH, LUT, 1024, 97_000_000))
            print(name, json.dumps(out[name]), flush=True)
            json.dump(out, open(os.path.join(HERE, 'plateau_phase2.json'), 'w'), indent=1)
