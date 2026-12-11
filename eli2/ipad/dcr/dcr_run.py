# DCR v0 on the iPad's third body (RG cell law on the reward-free STAY0c/EQ2 world). Definition from chat 14 (Aster) 12-11, proposed to
# Codex: NOT TO BE SCORED until Codex OKs the definition. Body: dcr_body.py (bit-exact to Mac s0c_body with RG genes off: dcr_check.py).
# World: reward-free, RG + TH7_0 (G gpl/ap/kih + X rst .5, gl 1.0), cue .3, bg .02, N 25, Tn 60. No food/reward term anywhere. Copies only.
# Train trials 0..999 under the arm's gate. DELAY: background-only episodes (cue 0, no ctx signal), plasticity still gated.
# Probe: STAY0c cleared probe (cleared=1: only w + wiring + dth kept), frozen, 10 reps x 2 ctx, at D = 0, 200, 1000.
# BIAS = (#choices of the world's preserving output over 20 probes)/20 - .5. Retention(D) = BIAS(D) - BIAS(0).
# Arms: none | activity (gate opens when this tick's layer fraction > pool avg) | yoked (random timing, per-world per-episode budget =
#   the activity arm's ACTUAL nonzero w changes in that episode, deficit carried, hard cap; final residual reported, target 0) |
#   eta_matched (eta x U_activity/U_none, ratio measured on separate pilot seeds 121M, 8 worlds) | off (no plasticity).
# Fresh seeds 120M, S=64 worlds. Host named in output.
import sys, os, json, hashlib, time, numpy as np
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'machine'))
import dcr_body as Q
GRID = dict(seed=120_000_000, pilot_seed=121_000_000, S=64, NTRAIN=1000, DS=(0, 200, 1000), rep=10, cue=.3, bg=.02, N=25, Tn=60)
X_RG = np.array([32768, 65536], np.int64)


def genome(eta_scale=1.0):
    G, TH, PH, LUT = Q.load(os.path.join(HERE, '..', '..', 'genome.npz'))
    G = G.copy(); TH = TH.copy(); TH[7] = 0; G[18], G[19], G[20] = 98304, 65208, 49152; G[22] = int(round(G[22] * eta_scale))
    return G, TH, PH, LUT


def life(args):
    s, arm, seed, ntrain, DS, budgets, eta_scale = args
    G, TH, PH, LUT = genome(eta_scale); N = GRID['N']; cue, bg = Q.Q32(GRID['cue']), Q.Q32(GRID['bg'])
    gm = {'none': 0, 'activity': 3, 'yoked': 4, 'eta_matched': 0, 'off': 0}[arm]; plast = 0 if arm == 'off' else 1
    role, Wc, w, U, E, sc = Q.birth(s, seed, G, N); pres = s % 2
    out = np.zeros(18, np.int64); dwo = np.zeros((2, 5), np.int64); gc = np.zeros(3, np.int64); ybd = np.zeros(3, np.int64)
    counts = []; deficit = 0; P = {}; ep = 0; total = ntrain + max(DS)
    for t in range(total + 1):
        d = t - ntrain
        if d in DS:
            res = np.zeros(4, np.int64)
            Q.probe(s, seed, G, TH, PH, LUT, N, cue, bg, role, Wc, w, U, E, sc, pres, 1, 50_000_000 + d * 10_000, GRID['rep'], res, X_RG)
            P[d] = (int(res[0]) + int(res[1])) / 20 - .5
        if t == total: break
        if gm == 4: ybd[0] = budgets[ep] + deficit; ybd[1] //= 2; ybd[2] //= 2      # recency-weighted r_est
        u0 = gc[2]; ctx = Q.rng32(seed, s, sc[9] + 1, 8_000_000) % 2; kcp = np.zeros(Q.KMAX, np.int64)
        Q.episode(s, seed, G, TH, PH, LUT, N, cue if t < ntrain else 0, bg, role, Wc, w, U, E, sc, ctx, pres, -1, 0, plast, 0, kcp, out,
                  GRID['Tn'], 15, 31, 0, dwo, 0, 1, gm, 1, 1, 0, gc, X_RG, ybd)
        counts.append(int(gc[2] - u0)); ep += 1
        if gm == 4: deficit = int(ybd[0])
    return dict(s=s, arm=arm, P=P, updates=int(gc[2]), counts=counts, residual=deficit)


def run(arms, seed, S, ntrain, DS, eta_scale, pool):
    R = {a: {} for a in arms}
    first = [a for a in arms if a != 'yoked']
    for r in pool.map(life, [(s, a, seed, ntrain, DS, None, eta_scale if a == 'eta_matched' else 1.0) for a in first for s in range(S)]): R[r['arm']][r['s']] = r
    if 'yoked' in arms:
        for r in pool.map(life, [(s, 'yoked', seed, ntrain, DS, np.array(R['activity'][s]['counts'], np.int64), 1.0) for s in range(S)]): R['yoked'][r['s']] = r
    return R


if __name__ == '__main__':
    from m1_layouts import host
    mode = sys.argv[1]; NP = int(os.environ.get('NPROC', 4))
    with Pool(NP) as pool:
        if mode == 'smoke':                                     # mechanics only: yoked count == activity count. No BIAS printed.
            R = run(['activity', 'yoked'], 999_000_000, 2, 60, (0, 20), 1.0, pool)
            for s in range(2):
                a, y = R['activity'][s], R['yoked'][s]
                print('world', s, 'activity', a['updates'], 'yoked', y['updates'], 'residual', y['residual'], 'EXACT' if a['updates'] == y['updates'] else 'NOT EXACT')
            sys.exit()
        print('host', json.dumps(host()), flush=True)
        print('setup sha256', hashlib.sha256(open(__file__, 'rb').read() + open(os.path.join(HERE, 'dcr_body.py'), 'rb').read()).hexdigest(), flush=True)
        Pp = run(['none', 'activity'], GRID['pilot_seed'], 8, GRID['NTRAIN'], (0,), 1.0, pool)
        ratio = np.mean([Pp['activity'][s]['updates'] for s in range(8)]) / np.mean([Pp['none'][s]['updates'] for s in range(8)])
        print('pilot update ratio activity/none', round(float(ratio), 4), flush=True)
        R = run(['none', 'activity', 'yoked', 'eta_matched', 'off'], GRID['seed'], GRID['S'], GRID['NTRAIN'], GRID['DS'], float(ratio), pool)
        json.dump(dict(grid=GRID, eta_ratio=float(ratio), results={a: list(R[a].values()) for a in R}), open(os.path.join(HERE, 'dcr_ipad_result.json'), 'w'))
        def ms(x): x = np.asarray(x, float); return f'{x.mean():+.3f}±{x.std(ddof=1) / np.sqrt(len(x)):.3f}'
        print(f"{'arm':12s} {'updates':>10s} {'BIAS0':>13s} {'BIAS200':>13s} {'BIAS1000':>13s} {'ret200':>13s} {'ret1000':>13s} residual")
        for a in R:
            V = list(R[a].values()); b = {d: [v['P'][d] for v in V] for d in GRID['DS']}
            print(f"{a:12s} {np.mean([v['updates'] for v in V]):10.0f} {ms(b[0])} {ms(b[200])} {ms(b[1000])} {ms(np.subtract(b[200], b[0]))} {ms(np.subtract(b[1000], b[0]))} {max(v['residual'] for v in V)}", flush=True)
