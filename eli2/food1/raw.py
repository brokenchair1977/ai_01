import time; from common import *
TH_nf = TH_B.copy(); TH_nf[10:15] = 0
for name, fm, th in [('SIGNAL', (0, 0, 0), TH_B), ('ENERGY', (1, 0, 0), TH_B), ('CYCLES x2', (2, 1, 0), TH_B), ('CYCLES x4', (2, 3, 0), TH_B),
                     ('COMMIT', (3, 0, 0), TH_B), ('QUIET .1', (4, F.Q32(.1), 0), TH_B), ('NONE', (5, 0, 0), TH_B)]:
    t0 = time.time(); o = battery(G_RG, th, PH0, fm, 256, 120_000_000)
    print(f'{name:10s}', ' | '.join(f'{c} {v[0]:.2f}/{v[1]:.2f}' for c, v in o.items()), f'{time.time()-t0:.0f}s', flush=True)
