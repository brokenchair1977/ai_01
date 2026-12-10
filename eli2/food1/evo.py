# Equal-budget law search per food. Genes: TH[16] + PH[4] + wus(G[7]) + mode param. Same budget, same train worlds, fresh seeds each generation.
import sys, json, time, numpy as np; from common import *
name = sys.argv[1]; GEN = int(sys.argv[2]) if len(sys.argv) > 2 else 20; LAM = 16; S = 128
MODE = {'SIGNAL': (0, 0), 'ENERGY': (1, 0), 'CYCLES': (2, 0), 'CYCLES+drive': (2, 1), 'COMMIT': (3, 0), 'COMMIT+drive': (3, 1),
        'QUIET': (4, 0), 'QUIET+drive': (4, 1), 'NONE': (5, 0)}[name]
P_INIT = {2: 2, 4: F.Q32(.1)}.get(MODE[0], 0)
def unpack(x):
    TH = x[:16].astype(np.int64); PH = x[16:20].astype(np.int64); G = G_RG.copy(); G[7] = max(int(x[20]), 0)
    p = int(x[21]); p = min(max(p, 0), 8) if MODE[0] == 2 else (min(max(p, 0), F.Q32(.5)) if MODE[0] == 4 else 0)
    return G, TH, PH, (MODE[0], p, MODE[1])
def fit(x, seed):
    G, TH, PH, fm = unpack(x); o = battery(G, TH, PH, fm, S, seed, TRAIN)
    return float(np.mean([(v[0] + v[1]) / 2 for v in o.values()])), o
rng = np.random.default_rng(1000 + sum(map(ord, name)))
best = np.concatenate([TH_B, PH0, [G_RG[7], P_INIT]]).astype(np.float64)
log = open(f'evo_{name}.jsonl', 'w')
for g in range(GEN):
    seed = 200_000_000 + 1_000_003 * g                               # fresh worlds every generation (no memorising seeds)
    pop = [best.copy()]
    for _ in range(LAM - 1):
        c = best.copy(); m = rng.random(22) < .3
        c[m] += rng.normal(0, .35, m.sum()) * np.maximum(np.abs(c[m]), 16384)
        if MODE[0] == 2: c[21] = best[21] + rng.integers(-1, 2)
        pop.append(c)
    t0 = time.time(); F_ = [fit(c, seed) for c in pop]; i = int(np.argmax([f for f, _ in F_])); best = pop[i]
    rec = dict(g=g, fit=round(F_[i][0], 3), parent_fit=round(F_[0][0], 3), scores=F_[i][1], x=[int(v) for v in best], sec=round(time.time() - t0))
    log.write(json.dumps(rec) + '\n'); log.flush(); print(name, g, rec['fit'], rec['parent_fit'], rec['sec'], flush=True)
