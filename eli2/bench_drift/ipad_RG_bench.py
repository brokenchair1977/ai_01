# iPad plateau B (gpl 98304, ap 65208, kih 98304) on Aster's drift/age bench (age_bench.py setup, fresh seed) + holdout v1 S=1024.
import sys, numpy as np; from multiprocessing import Pool
import age_bench as A, body_h as B
A.SEED = 67_000_041
G_B = A.G0.copy(); G_B[18], G_B[19], G_B[20] = 98304, 65208, 98304
G_R = np.append(A.G0.copy(), 0); G_R[18], G_R[19], G_R[20], G_R[23] = 98304, 65208, 49152, 32768
G_RG = np.append(A.G0.copy(), [0, 0]); G_RG[18], G_RG[19], G_RG[20], G_RG[23], G_RG[24] = 98304, 65208, 49152, 32768, 65536
ARMS = {'RG+TH7_0': (G_RG, {7: 0}), 'TH7_0': (A.G0, {7: 0}), 'B+TH7_0': (G_B, {7: 0}), 'R+TH7_0': (G_R, {7: 0}), }
def run(a):
    name, s = a; G, thx = ARMS[name]; A.G0 = G; A.V['x'] = (0, 0, thx); r = A.one(('x', s)); r['v'] = name; return r
if __name__ == '__main__':
    with Pool(16) as p: R = p.map(run, [(n, s) for n in ARMS for s in range(600, 664)])
    for n in ARMS:
        for lab, par in (('NEG', 0), ('POS', 1)):
            X = [r for r in R if r['v'] == n and r['s'] % 2 == par]; g = lambda c, k: np.mean([r[c][k] for r in X])
            df = np.array([r['old']['first'] - r['new']['first'] for r in X]); dm = np.array([r['old']['m_late'] - r['new']['m_late'] for r in X])
            print(f"{n:8s} {lab}: first old/new {g('old','first'):.2f}/{g('new','first'):.2f} (diff {df.mean():+.2f}±{df.std(ddof=1)/np.sqrt(len(df)):.2f}) sustained {g('old','sus'):.2f}/{g('new','sus'):.2f} frozen-first {g('frz','first'):.1f} | margin 11-20 diff {dm.mean():+.2f}±{dm.std(ddof=1)/np.sqrt(len(dm)):.2f} | aged ret {np.mean([r['ret'] for r in X]):.2f} w {np.mean([r['w'] for r in X]):.3f}", flush=True)
    for n, (G, thx) in ARMS.items():
        TH = A.TH0.copy()
        for i, x in thx.items(): TH[i] = x
        row = []
        for i, (c, (N, cue, gap, dec, bur, Tf)) in enumerate(B.CONDS.items()):
            Rr, Y, _, _ = B.run_worlds(1024, 106_000_000 + 104729 * i, G, TH, A.PH, A.LUT, N, B.Q32(cue), B.Q32(.02), gap, dec, bur, 90, Tf, 1, np.zeros(3, np.int64))
            row.append(f'{c} {B.score(Rr, Y, 30)}')
        print(f'holdout {n:8s}', ' | '.join(row), flush=True)
