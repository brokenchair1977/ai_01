# iPad neuron bench N8: is RG's learning rate ~2x too high? Grid fixed in advance (committed before any run).
# Trigger: N6 phase 2, P2 eta*1 (consolidate every 2nd tick at the same eta = half the mean rate) scored .7278 vs RG .7085 (+.019),
# all NEG rows within .03. Two explanations; Rule 4: test both, side by side:
#   (a) RATE: RG's eta (G[22] = 409244) is too high -> a dense eta/2 row matches P2 eta*1.
#   (b) GATING: skipping alternate ticks itself helps (decorrelates updates) -> P2 eta*1 beats dense eta/2.
# Rows (RG + TH7_0 base): eta x {1, .75, .5, .35, .25} dense; P2 eta*1 (thrum X[7]=2); P2 eta*.5. Plus RG learning-OFF.
# Single phase, S=1024, fresh seeds 115M (the phase-1-like ranking already happened in N6). Also age/drift is NOT tested here:
# a lower eta changes learning speed, so any winner goes to Aster for age/drift/EQ2 before it touches the candidate line.
# Decision rule (pre-registered): (a) if |dense eta/2 - P2 eta*1| <= .01 ; (b) if P2 eta*1 - dense eta/2 > .01 ; else (a') dense wins.
# A row is a CANDIDATE if score >= RG + .01 and every NEG row (cue10, decoy, cue10_dec) within .03 of RG.
import sys, os, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ELI2 = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, ELI2); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'machine'))
import eli2_body as B
from n4_grid import genome, bench
from m1_layouts import host

RG_LAW = dict(gpl=1.5, ap=.995, kih=.75)
ROWS = [(f'eta{f}', f, 0) for f in (1, .75, .5, .35, .25)] + [('P2_eta1', 1, 2), ('P2_eta.5', .5, 2)]

if __name__ == '__main__':
    G0, TH0, PH, LUT = B.load(os.path.join(ELI2, 'genome.npz'))
    TH = TH0.copy(); TH[7] = 0; out = {'host': host()}
    for name, f, P in ROWS:
        G = genome(G0, RG_LAW); G[22] = int(round(G0[22] * f))
        X = np.array([32768, 0, 0, 65536, 0, 0, 0, P, 0, 0], np.int64)
        t0 = time.time(); out[name] = dict(on=bench(G, TH, PH, LUT, X, 1024, 115_000_000))
        if name == 'eta1': out[name]['off'] = bench(G, TH, PH, LUT, X, 1024, 115_000_000, 0)
        print(name, json.dumps(out[name]), round(time.time() - t0), flush=True)
        json.dump(out, open(os.path.join(HERE, 'n8_eta.json'), 'w'), indent=1)
