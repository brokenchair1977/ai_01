# Why does a fixed world slowly lose margin? Track weights and the per-type response over 400 blocks of one unchanging world.
import numpy as np, eli2_body as B
G, TH, PH, LUT = B.load('genome.npz'); N, cue, bg, TR, SEED = 25, B.Q32(.3), B.Q32(.02), 30, 77_000_001
rows = []
for s in range(8):
    lines, Wc, w, U, sc = B.birth(s, SEED, G, N, 0); r = np.zeros(TR, np.int64); t = np.zeros(TR, np.int64); tr = []
    for b in range(400):
        B.trials(s, SEED, G, TH, PH, LUT, N, cue, bg, 0, 0, 0, TR, 0, 1, lines, Wc, w, U, sc, r, t)
        tr.append([r[t == j].mean() if (t == j).any() else np.nan for j in range(3)] + [w.mean() / 65536, (w > 0).mean(), np.percentile(w, 99) / 65536])
    rows.append(tr)
R = np.array(rows)  # world, block, [A,B,D,wmean,wfrac,w99]
for a, b in [(30, 40), (90, 100), (190, 200), (390, 400)]:
    neg = R[0::2, a:b].mean((0, 1)); pos = R[1::2, a:b].mean((0, 1))
    print(f'blocks {a}-{b}: NEG fed A,B {neg[0]:.2f},{neg[1]:.2f} unfed D {neg[2]:.2f} | POS unfed A,B {pos[0]:.2f},{pos[1]:.2f} fed D {pos[2]:.2f} | wmean {R[:,a:b,3].mean():.4f} w>0 {R[:,a:b,4].mean():.2f} w99 {R[:,a:b,5].mean():.3f}')
