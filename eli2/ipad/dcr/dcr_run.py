# DCR v0 on the iPad's third body (RG cell law on the reward-free STAY0c/EQ2 world). Definition from chat 14 (Aster) 12-11, proposed to
# Codex: NOT TO BE SCORED until Codex OKs the definition. Body: dcr_body.py (bit-exact to Mac s0c_body with RG genes off: dcr_check.py).
# World: reward-free, RG + TH7_0 (G gpl/ap/kih + X rst .5, gl 1.0), cue .3, bg .02, N 25, Tn 60. No food/reward term anywhere. Copies only.
# Train trials 0..999 under the arm's gate. DELAY: background-only episodes (cue 0, no ctx signal), plasticity still gated.
# Probe: STAY0c cleared probe (cleared=1: only w + wiring + dth kept), frozen, 10 reps x 2 ctx, at D = 0, 200, 1000.
# BIAS = (#choices of the world's preserving output over 20 probes)/20 - .5. Retention(D) = BIAS(D) - BIAS(0).
# Edits 12-11 (chat 14 / Mac, accepted by Aster): delay = dly episodes (bg only, no cue, no consequence window); 256 worlds; BIRTH probe;
# arm act_off_delay (activity in training, learning off in delay); open ticks logged; yoked leftover deficit flushed with logged extra
# delay episodes, probed before (D=1000, same episode count) and after the flush.
# Arms: none | activity (gate opens when this tick's layer fraction > pool avg) | yoked (random timing, per-world per-episode budget =
#   the activity arm's ACTUAL nonzero w changes in that episode, deficit carried, hard cap; final residual reported, target 0) |
#   eta_matched (eta x U_activity/U_none, ratio measured on separate pilot seeds 121M, 8 worlds) | off (no plasticity).
# Fresh seeds 120M, S=64 worlds. Host named in output.
import sys, os, json, hashlib, time, numpy as np
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'machine'))
import dcr_body as Q
GRID = dict(seed=120_000_000, pilot_seed=121_000_000, S=256, NTRAIN=1000, DS=(0, 200, 1000), rep=10, cue=.3, bg=.02, N=25, Tn=60)
X_RG = np.array([32768, 65536], np.int64)


def genome(eta_scale=1.0):
    G, TH, PH, LUT = Q.load(os.path.join(HERE, '..', '..', 'genome.npz'))
    G = G.copy(); TH = TH.copy(); TH[7] = 0; G[18], G[19], G[20] = 98304, 65208, 49152; G[22] = int(round(G[22] * eta_scale))
    return G, TH, PH, LUT


def life(args):
    s, arm, seed, ntrain, DS, budgets, eta_scale = args
    G, TH, PH, LUT = genome(eta_scale); N = GRID['N']; cue, bg = Q.Q32(GRID['cue']), Q.Q32(GRID['bg'])
    gm = {'none': 0, 'activity': 3, 'yoked': 4, 'eta_matched': 0, 'off': 0, 'act_off_delay': 3}[arm]
    role, Wc, w, U, E, sc = Q.birth(s, seed, G, N); pres = s % 2
    out = np.zeros(18, np.int64); dwo = np.zeros((2, 5), np.int64); gc = np.zeros(3, np.int64); ybd = np.zeros(3, np.int64)
    counts = []; deficit = 0; P = {}; total = ntrain + max(DS); flush = 0; open_tr = open_dl = 0

    def probe(tag, d):
        res = np.zeros(4, np.int64)
        Q.probe(s, seed, G, TH, PH, LUT, N, cue, bg, role, Wc, w, U, E, sc, pres, 1, 50_000_000 + d * 10_000, GRID['rep'], res, X_RG)
        P[tag] = (int(res[0]) + int(res[1])) / 20 - .5

    def ep(t, budget):
        nonlocal deficit
        dl = t >= ntrain
        plast = 0 if (arm == 'off' or (arm == 'act_off_delay' and dl)) else 1
        if gm == 4: ybd[0] = budget + deficit; ybd[1] //= 2; ybd[2] //= 2      # recency-weighted r_est
        u0 = gc[2]; o0 = gc[0]; ctx = Q.rng32(seed, s, sc[9] + 1, 8_000_000) % 2; kcp = np.zeros(Q.KMAX, np.int64)
        Q.episode(s, seed, G, TH, PH, LUT, N, 0 if dl else cue, bg, role, Wc, w, U, E, sc, ctx, pres, -1, 0, plast, 0, kcp, out,
                  GRID['Tn'], 15, 31, 0, dwo, 0, 1, gm, 1, 1, 0, gc, X_RG, ybd, 1 if dl else 0)
        if gm == 4: deficit = int(ybd[0])
        return int(gc[2] - u0), int(gc[0] - o0)

    probe('birth', -1)
    for t in range(total + 1):
        d = t - ntrain
        if d in DS: probe(d, d)
        if t == total: break
        c, o = ep(t, budgets[t] if gm == 4 else 0); counts.append(c)
        if t < ntrain: open_tr += o
        else: open_dl += o
    while gm == 4 and deficit > 0 and flush < 200:               # flush a leftover deficit with extra delay episodes (logged); probe after
        ep(total + flush, 0); flush += 1
    if gm == 4 and flush: probe('flushed', max(DS) + flush)
    return dict(s=s, arm=arm, P=P, updates=int(gc[2]), counts=counts, residual=deficit, flush=flush, open_train=open_tr, open_delay=open_dl)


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
                print('world', s, 'activity', a['updates'], 'yoked', y['updates'], 'residual', y['residual'], 'flush', y['flush'], 'EXACT' if a['updates'] == y['updates'] else 'NOT EXACT')
            sys.exit()
        print('host', json.dumps(host()), flush=True)
        print('setup sha256', hashlib.sha256(open(__file__, 'rb').read() + open(os.path.join(HERE, 'dcr_body.py'), 'rb').read()).hexdigest(), flush=True)
        Pp = run(['none', 'activity'], GRID['pilot_seed'], 8, GRID['NTRAIN'], (0,), 1.0, pool)
        ratio = np.mean([Pp['activity'][s]['updates'] for s in range(8)]) / np.mean([Pp['none'][s]['updates'] for s in range(8)])
        print('pilot update ratio activity/none', round(float(ratio), 4), flush=True)
        R = run(['none', 'activity', 'yoked', 'eta_matched', 'act_off_delay', 'off'], GRID['seed'], GRID['S'], GRID['NTRAIN'], GRID['DS'], float(ratio), pool)
        json.dump(dict(grid=GRID, eta_ratio=float(ratio), results={a: list(R[a].values()) for a in R}), open(os.path.join(HERE, 'dcr_ipad_result.json'), 'w'))
        def ms(x): x = np.asarray(x, float); return f'{x.mean():+.3f}±{x.std(ddof=1) / np.sqrt(len(x)):.3f}'
        print(f"{'arm':14s} {'updates':>10s} {'open_tr':>8s} {'open_dl':>8s} {'BIRTH':>13s} {'BIAS0':>13s} {'BIAS200':>13s} {'BIAS1000':>13s} {'ret1000':>13s} {'B1000/B0 (B0>0)':>16s} n+ flushmax resid")
        for a in R:
            V = list(R[a].values()); b = {d: [v['P'][d] for v in V] for d in ['birth'] + list(GRID['DS'])}
            pos = [v for v in V if v['P'][0] > 0]; rat = [v['P'][1000] / v['P'][0] for v in pos]
            print(f"{a:14s} {np.mean([v['updates'] for v in V]):10.0f} {np.mean([v['open_train'] for v in V]):8.0f} {np.mean([v['open_delay'] for v in V]):8.0f} {ms(b['birth'])} {ms(b[0])} {ms(b[200])} {ms(b[1000])} "
                  f"{ms(np.subtract(b[1000], b[0]))} {ms(rat) if len(rat) > 1 else 'n/a':>16s} {len(pos)} {max(v['flush'] for v in V)} {max(v['residual'] for v in V)}", flush=True)
            if a == 'yoked' and any(v['flush'] for v in V): print('  yoked after flush:', ms([v['P'].get('flushed', v['P'][1000]) for v in V]), flush=True)
