# ROUTE (a) controls (Mac 12-10; chat 14 referee). Worlds 820-835 (fresh), train 1000, fast plasticity OFF.
# C1 S sweep 32/64/128 contingent. C2 YOKED-TRAIN: same erase COUNT and episode pattern as the contingent S=128 arm of the same world,
#   forced (non-contingent: the erase follows the recorded schedule, not the body's choice). C3 erosion vs non-contingent delay rate
#   p in .05/.10/.25/.50 for S=64 and 128. Recall points /96.
import os, sys, json, numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import long_active as L, pure_body as body
PS = (.05, .10, .25, .50)
def run(world, S, sched=None):
    G, TH, PH, LUT = body.load('genome.npz'); TH = TH.copy(); TH[7] = 0; law = (G, TH, PH, LUT)
    role, Wc, *st = body.birth(world, L.SEED, G, 25); fixed = role, Wc; rec = []
    for e in range(1000):
        ctx = int(body.rng32(L.SEED, world, e, 8_000_000) % 2)
        cons = -1 if sched is None else sched[e]
        L.trial(world, law, fixed, st, ctx, 0, 0, plastic=0, tfS=S, consequence=cons); rec.append(int(L.trial.out[1]))
    out = dict(d0=L.recall(world, law, fixed, st), erases=sum(rec))
    for p in PS:
        s2 = [x.copy() for x in st]
        for e in range(1000):
            cons = 1 if body.rng32(L.SEED, world, 50_000 + e, 8_100_000) < int(p * (1 << 32)) else 0
            L.trial(world, law, fixed, s2, 0, 0, 0, plastic=0, cue=0, consequence=cons, tfS=S)
        out[f'noisy{p}'] = L.recall(world, law, fixed, s2)
    return out, rec
def job(a):
    world, S = a
    c, rec = run(world, S); res = {'world': world, 'S': S, 'cont': c}
    if S in (64, 128): res['yoked'] = run(world, S, sched=rec)[0]
    return res
if __name__ == '__main__':
    W = range(820, 836)
    with Pool(12) as p: R = p.map(job, [(w, S) for S in (32, 64, 128) for w in W])
    json.dump(R, open('tf_controls.json', 'w'))
    def ms(x): x = np.asarray(x, float); return f'{x.mean():5.1f}±{x.std(ddof=1)/np.sqrt(len(x)):4.1f}'
    for S in (32, 64, 128):
        rr = [r for r in R if r['S'] == S]
        for kind in ('cont', 'yoked'):
            if kind not in rr[0]: continue
            g = lambda k: [r[kind][k] for r in rr]
            print(f"S {S:4d} {kind:6s} erases {np.mean(g('erases')):6.1f} D0 {ms(g('d0'))} | delay noisy p " + ' '.join(f"{p}: {ms(g(f'noisy{p}'))}" for p in PS))
