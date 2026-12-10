# Drift fix bench (grid fixed in advance). Per variant, 16 worlds (even NEG, odd POS):
#  RET: margin blocks 30-40 vs 390-400 on one unchanging world (plast on);  FRZ: same but plasticity frozen after block 40
#  (c): after the 400-block life, the world's meaning changes; old vs newborn, 20 blocks: mean margin + blocks to first d>=1; old with plast off must fail.
import sys, os, json, numpy as np; sys.path.insert(0, '..'); from multiprocessing import Pool
import body_h as B
G0, TH0, PH, LUT = B.load('../genome.npz'); N, cue, bg, TR, SEED = 25, B.Q32(.3), B.Q32(.02), 30, 77_000_001
W0SUM = 600 * int(G0[8])
VARIANTS = {'base': (0, 0, 0, {}), 'TH7_0': (0, 0, 0, {7: 0}), 'leak1e-5': (1, 42950, 0, {}), 'leak1e-4': (1, 429497, 0, {}),
            'scale2x': (2, 0, 2 * W0SUM, {}), 'scale3x': (2, 0, 3 * W0SUM, {})}
def blocks(s, G, TH, st, n, pl, hv):
    lines, Wc, w, U, sc = st; r = np.zeros(TR, np.int64); t = np.zeros(TR, np.int64); out = []
    for _ in range(n):
        B.trials(s, SEED, G, TH, PH, LUT, N, cue, bg, 0, 0, 0, TR, 0, pl, lines, Wc, w, U, sc, r, t, hv)
        m = [r[t == j].mean() if (t == j).any() else 0 for j in range(3)]
        out.append((min(m[0], m[1]) - m[2]) if s % 2 == 0 else (m[2] - max(m[0], m[1])))
    return out
def cp(st): return tuple(a.copy() for a in st)
def one(args):
    name, s = args; mode, l, cap, thx = VARIANTS[name]; hv = np.array([mode, l, cap], np.int64)
    TH = TH0.copy(); [TH.__setitem__(i, v) for i, v in thx.items()]
    st = B.birth(s, SEED, G0, N, 0); a = blocks(s, G0, TH, st, 40, 1, hv); frz = cp(st)
    b = blocks(s, G0, TH, st, 360, 1, hv); f = blocks(s, G0, TH, frz, 360, 0, hv)
    wm = float(st[2].mean()) / 65536
    new = B.birth(s, SEED, G0, N, 1)[0]; old = cp(st); old = (new.copy(),) + old[1:]; oldf = cp(old)
    co = blocks(s, G0, TH, old, 20, 1, hv); cf = blocks(s, G0, TH, oldf, 20, 0, hv)
    nb = B.birth(s, SEED, G0, N, 0); nb = (new.copy(),) + nb[1:]; cn = blocks(s, G0, TH, nb, 20, 1, hv)
    first = lambda x: next((i + 1 for i, v in enumerate(x) if v >= 1), 21)
    return dict(v=name, s=s, ret_early=np.mean(a[30:40]), ret_late=np.mean(b[-10:]), frz_late=np.mean(f[-10:]), wmean=wm,
                c_old=np.mean(co), c_new=np.mean(cn), c_oldfrz=np.mean(cf), t_old=first(co), t_new=first(cn))
if __name__ == '__main__':
    jobs = [(v, s) for v in VARIANTS for s in range(16)]
    with Pool(16) as p: R = p.map(one, jobs)
    json.dump(R, open('fix_bench.json', 'w'), default=float)
    for v in VARIANTS:
        for lab, par in (('NEG', 0), ('POS', 1)):
            X = [r for r in R if r['v'] == v and r['s'] % 2 == par]; g = lambda k: np.mean([r[k] for r in X])
            print(f"{v:9s} {lab}: RET {g('ret_early'):.2f}->{g('ret_late'):.2f} (frozen {g('frz_late'):.2f}) w {g('wmean'):.3f} | (c) old {g('c_old'):.2f} t{g('t_old'):.1f}  newborn {g('c_new'):.2f} t{g('t_new'):.1f}  old-frozen {g('c_oldfrz'):.2f}")
