# Fix: the same-world yoke is degenerate (same body, same choices -> same erases). YOKED now replays the contingent erase schedule of
# world w+1 (cyclic within 820-835), so erase count is matched but timing is unrelated to this body's choices. S 64, 128.
import os, sys, json, numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tf_controls as C
W = list(range(820, 836))
def sched(a):
    w, S = a; return C.run(w, S)[1]
def yk(a):
    w, S, sc = a; o = C.run(w, S, sched=sc)[0]; o['world'] = w; o['S'] = S; return o
if __name__ == '__main__':
    with Pool(12) as p:
        sc = {(w, S): s for (w, S), s in zip([(w, S) for S in (64, 128) for w in W], p.map(sched, [(w, S) for S in (64, 128) for w in W]))}
        R = p.map(yk, [(w, S, sc[(W[(i + 1) % len(W)], S)]) for S in (64, 128) for i, w in enumerate(W)])
    json.dump(R, open('tf_yoke2.json', 'w'))
    def ms(x): x = np.asarray(x, float); return f'{x.mean():5.1f}±{x.std(ddof=1)/np.sqrt(len(x)):4.1f}'
    for S in (64, 128):
        rr = [r for r in R if r['S'] == S]
        print(f"S {S} YOKED(other world's schedule) erases {np.mean([r['erases'] for r in rr]):.1f} D0 {ms([r['d0'] for r in rr])} | noisy .05 {ms([r['noisy0.05'] for r in rr])} .5 {ms([r['noisy0.5'] for r in rr])}")
