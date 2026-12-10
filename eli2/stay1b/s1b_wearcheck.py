# WEAR preconditions (Mac 12-10), single bodies in the FLOW world, no economy: (1) does income depend on learned w?
# (2) after w damage, does the ordinary plasticity restore income? damage at tick 40k: none | zero 50% of w | scramble (permute) w.
import os, sys, numpy as np
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
T, TD = 120_000, 40_000
def life(a):
    gi, s, dmg, plast_after = a
    import stay1_arena as A, stay1_seed as S, stay1b_run as R
    P, cthr = R.params(); GEN0, LUT = S.seeds(cthr=cthr, cfrac=32768, nbank=200_000); G = GEN0[gi].copy()
    Wc = np.zeros((A.KMAX, A.N), np.int64); w = np.zeros(A.KMAX, np.int64); wtr = np.zeros(A.KMAX, np.int64)
    U = np.zeros((7, A.KMAX), np.int64); sc = np.zeros(12, np.int64); lines = np.zeros(A.N, np.int64)
    bid = 1000 + s; seed = 930_000 + s; A.build(bid, seed, G, Wc, w, lines)
    inc = np.zeros(T // 4000, np.int64)
    for t in range(T):
        if t == TD and dmg:
            rs = np.random.default_rng(s)
            if dmg == 1: w[rs.random(A.KMAX) < .5] = 0
            else: w[:] = w[rs.permutation(A.KMAX)]
        pl = 1 if (t < TD or plast_after) else 0
        _, i_, _ = A.tick(bid, seed, G, LUT, Wc, w, wtr, U, sc, lines, 1, int(P[11]), int(P[12]), int(P[8]), int(P[9]), int(P[10]), int(P[1]), int(P[2]), pl, int(P[14]), int(P[15]))
        inc[t // 4000] += i_
    return gi, s, dmg, plast_after, inc
if __name__ == '__main__':
    jobs = [(gi, s, d, p) for gi in (0, 1) for s in range(6) for d in (0, 1, 2) for p in (1, 0)]
    with Pool(12) as pool: out = pool.map(life, jobs)
    for gi in (0, 1):
        for d in (0, 1, 2):
            for p in (1, 0):
                X = np.array([o[4] for o in out if o[0] == gi and o[2] == d and o[3] == p]) / 1e6
                pre, post1, late = X[:, 6:10].mean(), X[:, 10:13].mean(), X[:, 25:].mean()
                print(f"genome {'L E'.split()[gi]} damage {['none', 'zero50%', 'scramble'][d]:8s} plastic-after {p}: income/4k-ticks (M) pre {pre:.2f} just-after {post1:.2f} late {late:.2f}")
