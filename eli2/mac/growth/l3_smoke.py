# L3/L5 reachability smoke (Mac 12-11): which stabilise settings are reachable? W1 only, train 1000, then D1000/D10000 quiet + flip.
import os, sys, numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import growth_run as GR
V = {f'{e}_{k}': dict(elig=1 if e == 'pre' else 0, **d) for e in ('pre',) for k, d in (('base', {}), ('th16n10', dict(th=16, nst=10)), ('ret10', dict(smode=1, nst=10)), ('ret20', dict(smode=1, nst=20)), ('ret40', dict(smode=1, nst=40)))}
for nm in ('PRES', 'COIN'):
    for v, d in V.items(): GR.ARMS[f'{nm}_{v}'] = GR.arm(L3=1 if nm == 'PRES' else 2, **d)
A = [a for a in GR.ARMS if a[:5] in ('PRES_', 'COIN_') and a.split('_', 1)[1] in V]
def job(x):
    GR.GRID.update(PS=(), DQ=(1000, 10000)); return GR.w1(x)
if __name__ == '__main__':
    W = int(os.environ.get('W', 2))
    with Pool(int(os.environ.get('NPROC', 7))) as p: R = p.map(job, [(s, a, 999_000_000) for a in A for s in range(W)], chunksize=1)
    print(f"{'arm':20s}   D0    D1000  D10000  flip  | at D0: live stable maxstore maxcount | train sprouts prunes erases")
    for a in A:
        r = [x for x in R if x['arm'] == a]; P = lambda k: np.mean([x['P'][k] for x in r]); L = np.mean([x['P']['D0_live'] for x in r], 0)
        T = np.mean([x['tsc_train'] for x in r], 0)
        print(f"{a:20s} {P('D0'):+.2f}  {P('D1000'):+.2f}  {P('D10000'):+.2f}  {P('flip'):+.2f} | {L[0]:5.0f} {L[1]:5.0f} {L[3]:5.0f} {L[4]:5.0f} | {T[3]:6.0f} {T[4]:6.0f} {T[2]:5.0f}", flush=True)
