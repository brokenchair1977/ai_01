# STAY1b small test: 2 seeds x FLOW/COPYERR0 x ECON 1,2,3 at H=200k; does turnover continue, where does K go?
import os, sys, numpy as np
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
def j(a):
    econ, seed, arm = a
    os.environ['ECON'] = str(econ); os.environ['NUMBA_NUM_THREADS'] = '2'
    import stay1b_run as S
    S.GRID['ycap'] = 2_000_000
    R, _ = S.one(seed, arm, 200_000)
    L = np.array(R['LOG']); G = np.array(R['GLOG'])
    return econ, seed, arm, R['births'], R['deaths'], [int(L[i, 1]) for i in (19, 99, 199)], [int(np.clip(G[i, 10], 10, 600)) for i in (19, 99, 199)]
if __name__ == '__main__':
    jobs = [(e, s, a) for e in (1, 2, 3) for s in (920_000, 920_011) for a in ('FLOW', 'COPYERR0')]
    with Pool(6) as p:
        for e, s, a, b, d, pop, K in p.imap(j, jobs):
            print(f'ECON {e} seed {s} {a:8s} births {b:6d} deaths {d:6d} pop@20k/100k/200k {pop} meanK {K}', flush=True)
