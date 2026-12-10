# iPad neuron bench N7: TRACE FLOOR. Grid fixed in advance (committed before any run). Derivation: TRACE_FLOOR_DERIVATION.md.
# Base: RG + tz + det + TH[7]=0 (the E law; hash 23aa1ec2..., passed on cloud x86 and Aster). Floor on xbar and e only (h untouched).
# X[10] mode (1 subtractive, 2 hard cut), X[11] F in LSB: 64 (1/1024 spike), 256 (1/256), 1024 (1/64). X[12]=1: count awake contacts.
# Phase 1: S=256, seeds 112M, all rows. Phase 2: base + top 3 by score, S=1024, fresh seeds 113M (on), base learning-OFF.
# Per row also: AWAKE fraction (contacts with xbar or e != 0, per tick; gap45, S=16, seed 114M) and dense ns/tick; host named.
# KEEPS rule (pre-registered): score within .01 of base, every NEG row (cue10, decoy, cue10_dec) within .03 of base.
# PAYS-TOWARD-EVENT rule: keeps AND awake fraction < .33 (E3: the event form beats dense only below ~1/3 awake).
import sys, os, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ELI2 = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, ELI2); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'machine'))
import eli2_body as B, eli2_neuron as NR
from n4_grid import genome, bench
from m1_layouts import host

RG_LAW = dict(gpl=1.5, ap=.995, kih=.75)
ROWS = [('E', (0, 0))] + [(f'{m}{F}', (1 if m == 'sub' else 2, F)) for m in ('sub', 'cut') for F in (64, 256, 1024)]


def xvec(f, awk=0):
    return np.array([32768, 0, 0, 65536, 0, 1, 1, 0, 0, 0, f[0], f[1], awk], np.int64)


def awake(G, TH, PH, LUT, f):
    N, cue, gap, dec, bur, Tf = B.CONDS['gap45']; tot = 0.0
    for s in range(16):
        a = (s, 114_000_000, G, TH, PH, LUT, N, B.Q32(cue), B.Q32(.02), gap, dec, bur, 90, Tf, 1)
        ticks = NR.world_life(*a, xvec(f, 0))[3] / (600 * (N + 1))
        tot += NR.world_life(*a, xvec(f, 1))[3] / (600 * ticks)
    return round(tot / 16, 4)


def timing(G, TH, PH, LUT, X):
    N, cue, gap, dec, bur, Tf = B.CONDS['gap45']
    args = (G, TH, PH, LUT, N, B.Q32(cue), B.Q32(.02), gap, dec, bur, 90, Tf, 1, X)
    NR.run_worlds(4, 111_000_000, *args)
    t = time.perf_counter(); NR.run_worlds(64, 111_000_000, *args); return round(time.perf_counter() - t, 3)


if __name__ == '__main__':
    G0, TH0, PH, LUT = B.load(os.path.join(ELI2, 'genome.npz'))
    TH = TH0.copy(); TH[7] = 0; G = genome(G0, RG_LAW); R = dict(ROWS)
    if sys.argv[1] == 'phase1':
        res = {'host': host()}
        for name, f in ROWS:
            t0 = time.time(); res[name] = bench(G, TH, PH, LUT, xvec(f), 256, 112_000_000)
            res[name]['awake'] = awake(G, TH, PH, LUT, f); res[name]['sec64'] = timing(G, TH, PH, LUT, xvec(f))
            print(name, json.dumps(res[name]), round(time.time() - t0), flush=True)
            json.dump(res, open(os.path.join(HERE, 'n7_phase1.json'), 'w'), indent=0)
    else:
        res = json.load(open(os.path.join(HERE, 'n7_phase1.json')))
        top = sorted((n for n in R if n != 'E'), key=lambda n: -res[n]['score'])[:3]
        out = {'host': host()}
        for n in ['E'] + top:
            out[n] = dict(on=bench(G, TH, PH, LUT, xvec(R[n]), 1024, 113_000_000), awake=res[n]['awake'])
            if n == 'E': out[n]['off'] = bench(G, TH, PH, LUT, xvec(R[n]), 1024, 113_000_000, 0)
            print(n, json.dumps(out[n]), flush=True)
            json.dump(out, open(os.path.join(HERE, 'n7_phase2.json'), 'w'), indent=1)
