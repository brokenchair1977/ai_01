# Age criterion bench (grid fixed before running). Fresh seed, 64 worlds. Age = 960 blocks (1,008,000 ticks) on one world.
# Then the meaning changes; old, newborn and old-frozen all start at the SAME tick (same RNG counters, same inputs) for 20 blocks.
# Reports: first block d>=1, sustained = fraction of blocks 6-20 with d>=1, mean margin blocks 1-20 and 11-20. Paired per world.
import sys, json, numpy as np; sys.path.insert(0, '..'); from multiprocessing import Pool
import body_h as B
G0, TH0, PH, LUT = B.load('../genome.npz'); N, cue, bg, TR, SEED = 25, B.Q32(.3), B.Q32(.02), 30, 64_000_019
AGE = 960
V = {'base': (0, 0, {}), 'TH7_0': (0, 0, {7: 0}), 'TH7_neg': (0, 0, {7: -6554}),
     'TH7_0+leak1e-5': (1, 42950, {7: 0}), 'TH7_0+leak1e-4': (1, 429497, {7: 0}), 'leak1e-4': (1, 429497, {})}
def blocks(s, TH, st, n, pl, hv):
    lines, Wc, w, U, sc = st; r = np.zeros(TR, np.int64); t = np.zeros(TR, np.int64); out = []
    for _ in range(n):
        B.trials(s, SEED, G0, TH, PH, LUT, N, cue, bg, 0, 0, 0, TR, 0, pl, lines, Wc, w, U, sc, r, t, hv)
        m = [r[t == j].mean() if (t == j).any() else 0 for j in range(3)]
        out.append((min(m[0], m[1]) - m[2]) if s % 2 == 0 else (m[2] - max(m[0], m[1])))
    return np.array(out)
def one(a):
    v, s = a; mode, lam, thx = V[v]; hv = np.array([mode, lam, 0], np.int64); TH = TH0.copy()
    for i, x in thx.items(): TH[i] = x
    st = B.birth(s, SEED, G0, N, 0); age = blocks(s, TH, st, AGE, 1, hv)
    new = B.birth(s, SEED, G0, N, 1)[0]; tick = st[4][5]
    old = (new.copy(),) + tuple(x.copy() for x in st[1:]); frz = tuple(x.copy() for x in old)
    nb = B.birth(s, SEED, G0, N, 0); nb = (new.copy(),) + nb[1:]; nb[4][5] = tick
    o = {}
    for k, (x, pl) in (('old', (old, 1)), ('new', (nb, 1)), ('frz', (frz, 0))):
        d = blocks(s, TH, x, 20, pl, hv)
        o[k] = dict(first=int(next((i + 1 for i, q in enumerate(d) if q >= 1), 21)), sus=float((d[5:] >= 1).mean()), m=float(d.mean()), m_late=float(d[10:].mean()))
    return dict(v=v, s=s, ret=float(age[-10:].mean()), w=float(st[2].mean()) / 65536, **o)
if __name__ == '__main__':
    with Pool(16) as p: R = p.map(one, [(v, s) for v in V for s in range(300, 364)])
    json.dump(R, open('age_bench.json', 'w'))
    for v in V:
        for lab, par in (('NEG', 0), ('POS', 1)):
            X = [r for r in R if r['v'] == v and r['s'] % 2 == par]
            g = lambda c, k: np.mean([r[c][k] for r in X]); df = np.array([r['old']['first'] - r['new']['first'] for r in X])
            dm = np.array([r['old']['m_late'] - r['new']['m_late'] for r in X])
            print(f"{v:15s} {lab}: first old/new/frz {g('old','first'):.2f}/{g('new','first'):.2f}/{g('frz','first'):.1f} (diff {df.mean():+.2f}±{df.std(ddof=1)/8:.2f}) | sustained {g('old','sus'):.2f}/{g('new','sus'):.2f}/{g('frz','sus'):.2f} | margin 11-20 {g('old','m_late'):.2f}/{g('new','m_late'):.2f} (diff {dm.mean():+.2f}±{dm.std(ddof=1)/np.sqrt(len(dm)):.2f}) | aged ret {np.mean([r['ret'] for r in X]):.2f} w {np.mean([r['w'] for r in X]):.3f}", flush=True)
