import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np, body_f as F
G0, TH0, PH0, LUT = F.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'genome.npz'))
G_RG = np.append(G0.copy(), [0, 0]); G_RG[18], G_RG[19], G_RG[20], G_RG[23], G_RG[24] = 98304, 65208, 49152, 32768, 65536
TH_B = TH0.copy(); TH_B[7] = 0                                   # v0.4 candidate law: RG + TH7_0
MODES = {'SIGNAL': 0, 'ENERGY': 1, 'CYCLES': 2, 'COMMIT': 3, 'QUIET': 4, 'NONE': 5}
TRAIN = ['gap45', 'cue10', 'decoy', 'cue10_dec']                 # 'base' (T fixed 50) kept as extra holdout-only check
def battery(G, TH, PH, fm, S, seed0, conds=None, ntr=90):
    out = {}
    for i, c in enumerate(conds or F.CONDS):
        N, cue, gap, dec, bur, Tf = F.CONDS[c]
        R, Y, EV, TO = F.run_worlds(S, seed0 + 104729 * i, G, TH, PH, LUT, N, F.Q32(cue), F.Q32(.02), gap, dec, bur, ntr, Tf, 1, np.zeros(3, np.int64), np.asarray(fm, np.int64))
        out[c] = F.score(R, Y, 30) + (int(EV.sum()),)
    return out
