# iPad neuron bench E1/E2: can the RG law be restated so learning CAN be exactly event-driven? Fixed in advance.
# Finding that motivates it (cloud x86, numpy probe, RG genes): at trial end the median contact trace xbar sits at 8 LSB = the
# round-to-nearest dead band 0.5/(1-ax), so it never reaches 0 and the contact is never exactly quiet (only dead cells are: 2.4%).
#   E1 tz : the per-contact decays (xbar, e, h) round toward zero, so quiet traces reach exactly 0.
#   E2 det: weights get a deterministic 32-bit carry (Q48 total), replacing the per-tick per-contact random rounding. With E1+E2,
#           a quiet contact's weight change depends only on broadcast quantities, which an event form can apply on wake (E3, next).
# Rows: RG, RG+tz, RG+det, RG+tz+det. All under TH[7]=0. Holdout S=1024, fresh seeds 107M; learning-OFF row for RG+tz+det.
# PRE-REGISTERED PASS (equivalence, not improvement): every NEG and POS row within .03 of RG, and the score within .01.
# If RG+tz+det passes, E3 (exact event form) proceeds on it. If not, the failing row says which restatement costs function.
import sys, os, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ELI2 = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, ELI2); sys.path.insert(0, HERE)
import eli2_body as B
from n4_grid import genome, bench

RG_LAW = dict(gpl=1.5, ap=.995, kih=.75)
ROWS = [('RG', (0, 0)), ('RG+tz', (1, 0)), ('RG+det', (0, 1)), ('RG+tz+det', (1, 1))]

if __name__ == '__main__':
    G0, TH0, PH, LUT = B.load(os.path.join(ELI2, 'genome.npz'))
    TH = TH0.copy(); TH[7] = 0; G = genome(G0, RG_LAW); out = {}
    for name, (tz, det) in ROWS:
        X = np.array([32768, 0, 0, 65536, 0, tz, det, 0, 0, 0], np.int64)
        t = time.time(); out[name] = dict(on=bench(G, TH, PH, LUT, X, 1024, 107_000_000))
        if name == 'RG+tz+det': out[name]['off'] = bench(G, TH, PH, LUT, X, 1024, 107_000_000, 0)
        print(name, json.dumps(out[name]), round(time.time() - t), flush=True)
        json.dump(out, open(os.path.join(HERE, 'e_result.json'), 'w'), indent=1)
