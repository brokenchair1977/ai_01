# iPad neuron bench N5: the plateau GATES learning or output, not drive. Grid fixed in advance (committed before any run).
# N4 showed gate-as-gain (h scales input) blurs cues like the push. Two other gates, X genes in eli2_neuron.py:
#   gl (Q16), N5a: a held unit stays ELIGIBLE for learning. The contact's learning trace becomes xbar + gl*h; drive is untouched.
#                  Rationale: xbar's tau (16 ticks) cannot carry credit across a 45-tick gap; h (tau 200) can.
#   go (Q16), N5b: a held unit drives its OUTPUT contact (w*go*h) without firing; the layer does not fire for later inputs.
# Every law runs with TH[7]=0 (Aster: R must ship with it). Base laws: R (gpl 1.5, ap .995, kih .75, rst .5) and
# R_nopush (gpl 0: h never pushes drive; only gates). Controls: E0, R, OFF.
# Phase 1: S=256, seeds 103M. Phase 2: E0, R + top 3, S=1024, fresh seeds 104M; rows on / learning OFF.
# WIN rule (pre-registered): beat R's score AND keep cue10, decoy and cue10_dec NEG within .05 of E0 (all under TH[7]=0).
import sys, os, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ELI2 = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, ELI2); sys.path.insert(0, HERE)
import eli2_body as B, eli2_neuron as NR
from n4_grid import genome, bench, Q16

R_LAW = dict(gpl=1.5, ap=.995, kih=.75)
NOPUSH = dict(R_LAW, gpl=0.0)
POINTS = [('E0', dict(), (0, 0, 0, 0, 0)), ('R', R_LAW, (.5, 0, 0, 0, 0)), ('OFF', dict(gpl=0.0), (0, 0, 0, 0, 0))]
for base_name, law in (('R', R_LAW), ('NP', NOPUSH)):
    for gl in (.5, 1.0, 2.0, 4.0):
        POINTS.append((f'{base_name}_gl{gl}', law, (.5, 0, 0, gl, 0)))
    for go in (.25, .5, 1.0):
        POINTS.append((f'{base_name}_go{go}', law, (.5, 0, 0, 0, go)))


def xvec(x):
    return np.array([Q16(x[0]), Q16(x[1]), int(x[2]), Q16(x[3]), Q16(x[4]), 0, 0, 0, 0, 0], np.int64)


if __name__ == '__main__':
    G0, TH0, PH, LUT = B.load(os.path.join(ELI2, 'genome.npz'))
    TH = TH0.copy(); TH[7] = 0
    if sys.argv[1] == 'phase1':
        res = {}
        for name, law, x in POINTS:
            t = time.time(); res[name] = bench(genome(G0, law), TH, PH, LUT, xvec(x), 256, 103_000_000)
            print(name, json.dumps(res[name]), round(time.time() - t, 1), flush=True)
            json.dump(res, open(os.path.join(HERE, 'n5_phase1.json'), 'w'), indent=0)
    else:
        res = json.load(open(os.path.join(HERE, 'n5_phase1.json')))
        P = {n: (l, x) for n, l, x in POINTS}
        top = [n for n in sorted(res, key=lambda n: -res[n]['score']) if n not in ('E0', 'R', 'OFF')][:3]
        out = {}
        for n in ['E0', 'R'] + top:
            G, X = genome(G0, P[n][0]), xvec(P[n][1])
            out[n] = dict(on=bench(G, TH, PH, LUT, X, 1024, 104_000_000), off=bench(G, TH, PH, LUT, X, 1024, 104_000_000, 0))
            print(n, json.dumps(out[n]), flush=True)
            json.dump(out, open(os.path.join(HERE, 'n5_phase2.json'), 'w'), indent=1)
