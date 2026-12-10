# iPad neuron bench N6: the Queen's THRUM. Grid fixed in advance (committed before any run). Derivation: THRUM_QUEEN_DERIVATION.md.
# The Queen grants consolidation slots: on which ticks the body pays for the dense learning step (dw + weight write).
# Traces (xbar, e, h) still run every tick inside the body. Base everywhere: RG + TH[7]=0 (the v0.4 candidate, hash bd0c1b26...).
# X genes (eli2_neuron.py): X[7] thP period (0 off), X[8] thS (1: eta*P keeps the mean rate), X[9] thA (1: spike|food, 2: food only).
# Rows: RG; periodic P in {2,4,8,16} x scale {eta*P, none}; as-needed spike|food; food-only. Plus RG learning-OFF.
# Phase 1: S=256, seeds 109M. Phase 2: RG + top 3 by score, S=1024, fresh seeds 110M (on), RG off.
# Timing: per row, warm, one fixed job (gap45, S=64, 90 trials, seed 111M); ns/tick and cost vs RG; host named.
# PAYS rule (pre-registered): score within .01 of RG, every NEG row (cue10, decoy, cue10_dec) within .03 of RG, wall cost down >= 20%.
import sys, os, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ELI2 = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, ELI2); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'machine'))
import eli2_body as B, eli2_neuron as NR
from n4_grid import genome, bench
from m1_layouts import host

RG_LAW = dict(gpl=1.5, ap=.995, kih=.75)
ROWS = [('RG', (0, 0, 0))]
for P in (2, 4, 8, 16):
    for sc in (1, 0):
        ROWS.append((f'P{P}_{"s" if sc else "n"}', (P, sc, 0)))
ROWS += [('need_spk_food', (0, 0, 1)), ('need_food', (0, 0, 2))]


def xvec(t):
    return np.array([32768, 0, 0, 65536, 0, 0, 0, t[0], t[1], t[2]], np.int64)


def timing(G, TH, PH, LUT, X):
    N, cue, gap, dec, bur, Tf = B.CONDS['gap45']
    args = (G, TH, PH, LUT, N, B.Q32(cue), B.Q32(.02), gap, dec, bur, 90, Tf, 1, X)
    NR.run_worlds(4, 111_000_000, *args)                                       # warm
    t = time.perf_counter(); NR.run_worlds(64, 111_000_000, *args); sec = time.perf_counter() - t
    ticks = 64 * 90 * ((20 + gap) + 20 + 1)                                    # us + 20 per trial (+1 inter-trial tick), approx
    return dict(sec=round(sec, 3), ns_tick=round(sec * 1e9 / ticks))


if __name__ == '__main__':
    G0, TH0, PH, LUT = B.load(os.path.join(ELI2, 'genome.npz'))
    TH = TH0.copy(); TH[7] = 0; G = genome(G0, RG_LAW); R = dict(ROWS)
    if sys.argv[1] == 'phase1':
        res = {'host': host()}
        for name, t in ROWS:
            t0 = time.time(); res[name] = bench(G, TH, PH, LUT, xvec(t), 256, 109_000_000)
            res[name]['timing'] = timing(G, TH, PH, LUT, xvec(t))
            print(name, json.dumps(res[name]), round(time.time() - t0), flush=True)
            json.dump(res, open(os.path.join(HERE, 'n6_phase1.json'), 'w'), indent=0)
    else:
        res = json.load(open(os.path.join(HERE, 'n6_phase1.json')))
        top = [n for n in sorted((n for n in R if n != 'RG'), key=lambda n: -res[n]['score'])][:3]
        out = {'host': host()}
        for n in ['RG'] + top:
            out[n] = dict(on=bench(G, TH, PH, LUT, xvec(R[n]), 1024, 110_000_000), timing=timing(G, TH, PH, LUT, xvec(R[n])))
            if n == 'RG': out[n]['off'] = bench(G, TH, PH, LUT, xvec(R[n]), 1024, 110_000_000, 0)
            print(n, json.dumps(out[n]), flush=True)
            json.dump(out, open(os.path.join(HERE, 'n6_phase2.json'), 'w'), indent=1)
