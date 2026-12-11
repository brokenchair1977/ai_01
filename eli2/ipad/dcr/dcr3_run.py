# DCR RUNG 3 on the iPad third body: memory keeping in the CONTACT (MEMORY_KEEPING_DERIVATION.md, from Brian's question "what stops
# biology forgetting?"). Pre-registered in DCR3_IPAD_PREREG.md; grid frozen at commit. Same body/world/probes/metrics as DCR v0/rung 2.
# M1 LATCH (bistable self-repairing contact) LP in {1, 8, 64}; M2 CASCADE (depth 0..4, step after K same-direction changes) K in {4, 8, 16};
# each with gate none (ungated) and activity (body-burst gate). Refs: none, activity, act_off_delay (ceiling), off.
# PHASE 1: S=64, seeds 124M, all rows. Selection (pre-registered): among M rows with D0 >= activity D0 - .03, the top 2 by D1000.
# PHASE 2: S=256 fresh seeds 125M: the 2 picks + an exact-count yoked twin each (twin carries the SAME contact law; only timing random),
#   + refs. PASS per pick: D0 >= activity D0 - .03 AND D0 >= its twin's D0 AND D1000 >= ceiling D1000 - .03.
# Shipping needs Aster's age bench on top (eta x.75 failed only there).
import sys, os, json, hashlib, numpy as np
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'machine'))
import dcr_body as Q
from dcr_run import genome, X_RG
GRID = dict(seed1=124_000_000, seed2=125_000_000, S1=64, S2=256, NTRAIN=1000, DS=(0, 200, 1000), rep=10, cue=.3, bg=.02, N=25, Tn=60, D=4)
ROWS = {'none': (0, (0, 0)), 'activity': (3, (0, 0)), 'act_off_delay': (3, (0, 0)), 'off': (0, (0, 0))}
for g, gm in (('none', 0), ('act', 3)):
    for lp in (1, 8, 64): ROWS[f'M1_LP{lp}_{g}'] = (gm, (1, lp))
    for K in (4, 8, 16, 64): ROWS[f'M2_K{K}_{g}'] = (gm, (2, K))


def life(args):
    s, arm, seed, budgets, base = args
    gm, (mode, p1) = ROWS[base]
    if arm.endswith('_yoked'): gm = 4
    G, TH, PH, LUT = genome(1.0); N = GRID['N']; cue, bg = Q.Q32(GRID['cue']), Q.Q32(GRID['bg']); ntrain, DS = GRID['NTRAIN'], GRID['DS']
    role, Wc, w, U, E, sc = Q.birth(s, seed, G, N); pres = s % 2
    out = np.zeros(18, np.int64); dwo = np.zeros((2, 5), np.int64); gc = np.zeros(3, np.int64); ybd = np.zeros(3, np.int64); gst = np.zeros(4, np.int64)
    mem = np.array([mode, p1, GRID['D']], np.int64); ms = np.zeros((3, 2, Q.KMAX), np.int64)
    counts = []; P = {}; total = ntrain + max(DS); flush = 0; st = dict(deficit=0, otr=0, odl=0)

    def probe(tag, d):
        res = np.zeros(4, np.int64)
        Q.probe(s, seed, G, TH, PH, LUT, N, cue, bg, role, Wc, w, U, E, sc, pres, 1, 50_000_000 + d * 10_000, GRID['rep'], res, X_RG)
        P[tag] = (int(res[0]) + int(res[1])) / 20 - .5

    def ep(t, budget):
        dl = t >= ntrain
        plast = 0 if (base == 'off' or (base == 'act_off_delay' and dl)) else 1
        if gm == 4: ybd[0] = budget + st['deficit']; ybd[1] //= 2; ybd[2] //= 2
        u0 = gc[2]; o0 = gc[0]; ctx = Q.rng32(seed, s, sc[9] + 1, 8_000_000) % 2; kcp = np.zeros(Q.KMAX, np.int64)
        Q.episode(s, seed, G, TH, PH, LUT, N, 0 if dl else cue, bg, role, Wc, w, U, E, sc, ctx, pres, -1, 0, plast, 0, kcp, out,
                  GRID['Tn'], 15, 31, 0, dwo, 0, 1, gm, 1, 1, 0, gc, X_RG, ybd, 1 if dl else 0, gst, mem, ms)
        if gm == 4: st['deficit'] = int(ybd[0])
        if dl: st['odl'] += int(gc[0] - o0)
        else: st['otr'] += int(gc[0] - o0)
        return int(gc[2] - u0)

    probe('birth', -1)
    for t in range(total + 1):
        d = t - ntrain
        if d in DS: probe(d, d)
        if t == total: break
        counts.append(ep(t, budgets[t] if gm == 4 else 0))
    while gm == 4 and st['deficit'] > 0 and flush < 200:
        ep(total + flush, 0); flush += 1
    if gm == 4 and flush: probe('flushed', max(DS) + flush)
    return dict(s=s, arm=arm, P=P, updates=int(gc[2]), counts=counts, residual=st['deficit'], flush=flush, open_train=st['otr'], open_delay=st['odl'],
                mean_depth=float(ms[0].mean()))


def ms_(x): x = np.asarray(x, float); return f'{x.mean():+.3f}±{x.std(ddof=1) / np.sqrt(len(x)):.3f}'


def table(R, DS):
    print(f"{'arm':18s} {'updates':>10s} {'open_tr':>8s} {'open_dl':>8s} {'BIRTH':>13s} {'D0':>13s} {'D200':>13s} {'D1000':>13s} {'ret1000':>13s} depth flushmax resid", flush=True)
    for a in R:
        V = list(R[a].values()); b = {d: [v['P'][d] for v in V] for d in ['birth'] + list(DS)}
        print(f"{a:18s} {np.mean([v['updates'] for v in V]):10.0f} {np.mean([v['open_train'] for v in V]):8.0f} {np.mean([v['open_delay'] for v in V]):8.0f} {ms_(b['birth'])} {ms_(b[0])} {ms_(b[200])} {ms_(b[1000])} "
              f"{ms_(np.subtract(b[1000], b[0]))} {np.mean([v['mean_depth'] for v in V]):.2f} {max(v['flush'] for v in V)} {max(v['residual'] for v in V)}", flush=True)
        if a.endswith('_yoked') and any(v['flush'] for v in V): print('  after flush:', ms_([v['P'].get('flushed', v['P'][1000]) for v in V]), flush=True)


if __name__ == '__main__':
    from m1_layouts import host
    mode = sys.argv[1]; NP = int(os.environ.get('NPROC', 4))
    print('host', json.dumps(host()), flush=True)
    print('setup sha256', hashlib.sha256(open(__file__, 'rb').read() + open(os.path.join(HERE, 'dcr_body.py'), 'rb').read()).hexdigest(), flush=True)
    with Pool(NP) as pool:
        if mode == 'phase1':
            R = {}
            for a in ROWS: R[a] = {r['s']: r for r in pool.map(life, [(s, a, GRID['seed1'], None, a) for s in range(GRID['S1'])])}
            json.dump({a: [{k: v for k, v in r.items() if k != 'counts'} for r in R[a].values()] for a in R}, open(os.path.join(HERE, 'dcr3_phase1.json'), 'w'))
            table(R, GRID['DS'])
            act0 = np.mean([v['P'][0] for v in R['activity'].values()])
            ok = [a for a in R if a.startswith('M') and np.mean([v['P'][0] for v in R[a].values()]) >= act0 - .03]
            picks = sorted(ok, key=lambda a: -np.mean([v['P'][1000] for v in R[a].values()]))[:2]
            json.dump(picks, open(os.path.join(HERE, 'dcr3_picks.json'), 'w')); print('PICKS', picks, flush=True)
        else:
            picks = json.load(open(os.path.join(HERE, 'dcr3_picks.json'))); R = {}
            for a in ['none', 'activity', 'act_off_delay', 'off'] + picks:
                R[a] = {r['s']: r for r in pool.map(life, [(s, a, GRID['seed2'], None, a) for s in range(GRID['S2'])])}
            for a in picks:
                R[a + '_yoked'] = {r['s']: r for r in pool.map(life, [(s, a + '_yoked', GRID['seed2'], np.array(R[a][s]['counts'], np.int64), a) for s in range(GRID['S2'])])}
            json.dump({a: [{k: v for k, v in r.items() if k != 'counts'} for r in R[a].values()] for a in R}, open(os.path.join(HERE, 'dcr3_phase2.json'), 'w'))
            table(R, GRID['DS'])
