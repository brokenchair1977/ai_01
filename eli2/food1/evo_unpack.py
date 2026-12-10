import numpy as np; from common import *
MODE = {'SIGNAL': (0, 0), 'ENERGY': (1, 0), 'CYCLES': (2, 0), 'CYCLES+drive': (2, 1), 'COMMIT': (3, 0), 'COMMIT+drive': (3, 1),
        'QUIET': (4, 0), 'QUIET+drive': (4, 1), 'NONE': (5, 0)}
def unpack(name, x):
    m = MODE[name]; TH = x[:16].astype(np.int64); PH = x[16:20].astype(np.int64); G = G_RG.copy(); G[7] = max(int(x[20]), 0)
    p = int(x[21]); p = min(max(p, 0), 8) if m[0] == 2 else (min(max(p, 0), F.Q32(.5)) if m[0] == 4 else 0)
    return G, TH, PH, (m[0], p, m[1])
