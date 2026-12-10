# Seed genomes for STAY1: arm L = RG + TH7=0 learning cell; arm E = E0 cell. Coupling genes start at gi = gd = gk = 0.
import numpy as np, os
import stay1_arena as A
def seeds(cthr, cfrac, nbank, gi=0, gd=0, gk=0):
    h = os.path.dirname(os.path.abspath(__file__)); p = os.path.join(h, '..', 'genome.npz')
    z = np.load(p if os.path.exists(p) else os.path.join(h, '..', 'ai_01_push', 'eli2', 'genome.npz'))
    G, TH, PH, LUT = z['G'].astype(np.int64), z['TH'].astype(np.int64), z['PH'].astype(np.int64), z['LUT'].astype(np.int64)
    out = []
    for arm in ('L', 'E'):
        g = np.zeros(A.NGEN, np.int64); g[:23] = G[:23]; g[A.I_TH:A.I_TH + 16] = TH; g[A.I_PH:A.I_PH + 4] = PH
        if arm == 'L':
            g[18], g[19], g[20], g[23], g[24] = 98304, 65208, 49152, 32768, 65536; g[A.I_TH + 7] = 0
        g[A.I_GI], g[A.I_GD], g[A.I_GK], g[A.I_CTHR], g[A.I_CFRAC], g[A.I_NBANK] = gi, gd, gk, cthr, cfrac, nbank
        out.append(g)
    return np.array(out), LUT
