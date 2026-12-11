# ROUTE (a) small test (Mac 12-10, pre-registered here before running). Codex pure body (bit-exact at tfS=0), TH7_0, worlds 800-815.
# Train 1000 episodes (EQ2 world, own consequence). Delay 1000 episodes, two kinds:
#   QUIET = background only, no cue, no consequence (Codex delay)  |  NOISY = background only + NON-CONTINGENT erases at the arm's own
#   training erase rate (random, drawn from the counter rng), so the third factor fires on events unrelated to any lesson.
# Arms: dense (fast plasticity, tfS 0) | ceiling (dense train, all learning off in delay) | tf S (fast OFF, third factor S) for S in
#   128, 512, 2048 | dense+tf512. Recall = Codex cleared probe (48 reps x 2 ctx, points).
# PASS (pre-registered): a tf arm with D0 >= dense D0 - 3 AND NOISY D1000 >= D0 - 3 AND NOISY D1000 > dense NOISY D1000 by >= 2 SE.
import os, sys, json, numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import long_active as L, pure_body as body
ARMS = {'dense': (1, 0, 1), 'ceiling': (1, 0, 0), 'tf128': (0, 128, 0), 'tf512': (0, 512, 0), 'tf2048': (0, 2048, 0), 'dense+tf512': (1, 512, 1)}
def life(a):
    world, arm = a; fast, S, fast_delay = ARMS[arm]
    G, TH, PH, LUT = body.load('genome.npz'); TH = TH.copy(); TH[7] = 0; law = (G, TH, PH, LUT)
    role, Wc, *st = body.birth(world, L.SEED, G, 25); fixed = role, Wc
    birth = L.recall(world, law, fixed, st); erases = 0
    for e in range(1000):
        ctx = int(body.rng32(L.SEED, world, e, 8_000_000) % 2)
        n = L.trial(world, law, fixed, st, ctx, 0, 0, plastic=fast, tfS=S)
        erases += 0
    d0 = L.recall(world, law, fixed, st); out = dict(world=world, arm=arm, birth=birth, d0=d0)
    p_er = int(.5 * (1 << 32))                                   # non-contingent erase rate (EQ2 training erases ~half the episodes)
    for kind in ('quiet', 'noisy'):
        s2 = [x.copy() for x in st]; upd = 0
        for e in range(1000):
            cons = 0
            if kind == 'noisy' and body.rng32(L.SEED, world, 50_000 + e, 8_100_000) < p_er: cons = 1
            upd += L.trial(world, law, fixed, s2, 0, 0, 0, plastic=fast_delay, cue=0, consequence=cons, tfS=S)
            upd += int(L.trial.last[0].sum()) if S else 0
        out[kind] = L.recall(world, law, fixed, s2); out[kind + '_writes'] = upd
    return out
if __name__ == '__main__':
    jobs = [(w, a) for a in ARMS for w in range(800, 816)]
    with Pool(12) as p: R = p.map(life, jobs)
    json.dump(R, open('tf_small.json', 'w'))
    def ms(x): x = np.asarray(x, float); return f'{x.mean():6.1f}±{x.std(ddof=1)/np.sqrt(len(x)):4.1f}'
    by = {(r['world'], r['arm']): r for r in R}; W = range(800, 816)
    for a in ARMS:
        g = lambda k: [by[(w, a)][k] for w in W]
        print(f"{a:12s} birth {ms(g('birth'))} D0 {ms(g('d0'))} QUIET {ms(g('quiet'))} NOISY {ms(g('noisy'))} | noisy-dense {ms(np.subtract(g('noisy'), [by[(w, 'dense')]['noisy'] for w in W]))} | delay writes {np.mean(g('noisy_writes'))/1e6:.2f}M")
