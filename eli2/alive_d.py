# Alive test (d): train a world to mastery, kill 10% of the body (cells: their claws and weights zeroed), keep living the SAME world.
# Pass = the task's margin returns within .1 of the pre-lesion value inside 1e5 ticks (~95 blocks). Also a 30% lesion and plast_off.
import sys, numpy as np, eli2_body as B
G, TH, PH, LUT = B.load('genome.npz'); N, cue, bg, TR, SEED = 25, B.Q32(.3), B.Q32(.02), 30, 77_000_001
def run(s, frac, plast_after):
    lines, Wc, w, U, sc = B.birth(s, SEED, G, N, 0); r = np.zeros(TR, np.int64); t = np.zeros(TR, np.int64)
    def blk(pl):
        B.trials(s, SEED, G, TH, PH, LUT, N, cue, bg, 0, 0, 0, TR, 0, pl, lines, Wc, w, U, sc, r, t)
        m = [r[t == j].mean() if (t == j).any() else 0 for j in range(3)]; neg = s % 2 == 0
        return (min(m[0], m[1]) - m[2]) if neg else (m[2] - max(m[0], m[1]))
    pre = np.mean([blk(1) for _ in range(40)][-10:])
    rng = np.random.default_rng(1000 + s); dead = rng.choice(600, int(600 * frac), replace=False)
    Wc[dead] = 0; w[dead] = 0; U[:, dead] = 0
    post = [blk(plast_after) for _ in range(95)]
    return pre, np.mean(post[:3]), np.mean(post[-10:])
for frac, pl in [(0, 1), (.1, 1), (.3, 1), (.5, 1), (.5, 0)]:
    R = np.array([run(s, frac, pl) for s in range(16)])
    ok = (R[:, 2] >= R[:, 0] - .1 * np.abs(R[:, 0])).mean()
    print(f'lesion {frac:.0%} plast {pl}: margin pre {R[:,0].mean():.2f}  right after {R[:,1].mean():.2f}  after 1e5 ticks {R[:,2].mean():.2f}  recovered {ok:.2f} of 16 worlds')
