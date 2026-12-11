# DCR RUNG 5 on the iPad third body: ROUTE (a) erase-as-third-factor (Mac pure_body rule, port bit-exact: dcr5_check.py) vs
# ROUTE (b) per-output slow state (population sum of the unit's own learned change -> its own drive), and A+B. Brian 12-11:
# "try both and what wins moves on, others are notes". Pre-registered in DCR5_ROUTE_A_PREREG.md (grid frozen at commit).
# Same world/probe/BIAS as DCR v0-3. Fast layer: off (plastic 0) | none (RG dense) | act (activity gate).
# PHASE 1: S=64, seeds 127M, all rows, quiet delay. Picks: the best A row, the best B row, the best AB row by D1000.
# PHASE 2: S=256, seeds 128M: picks + refs; per pick a YOKED twin (erase schedule recorded from world (s+1)%S, forced) and
#   non-contingent delay branches p in {.05,.20,.50} (1000 delay episodes, cue 0, erase with prob p, from the D0 state).
# PASS per pick: D1000 >= +.30 AND D1000(cont) - D1000(yoked) >= +.25 with 95% bootstrap CI > 0 AND its lesion ref |D1000| <= .05.
# WINNER = the passing pick with the highest D1000; it moves on. Every other row is a note.
import sys, os, json, hashlib, numpy as np
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'machine'))
import dcr_body as Q
from dcr_run import genome, X_RG
GRID = dict(seed1=127_000_000, seed2=128_000_000, S1=64, S2=256, NTRAIN=1000, DS=(0, 200, 1000), rep=10, cue=.3, bg=.02, N=25, Tn=60, PS=(.05, .20, .50))
FAST = {'off': (0, 0), 'none': (0, 1), 'act': (3, 1)}            # (gmode, plastic)
ROWS = {f'ref_{f}': (f, 0, 0) for f in FAST}                    # lesion refs: tf all zero
for f in FAST:
    for S in (32, 64, 128): ROWS[f'A_S{S}_{f}'] = (f, S, 0)
for f in ('none', 'act'):
    for b in (1, 4): ROWS[f'B_b{b}_{f}'] = (f, 0, b)
    ROWS[f'AB_S64_b4_{f}'] = (f, 64, 4)


def life(args):
    s, row, seed, S, sched, noisy = args
    f, tfS, b = ROWS[row]; gm, pl = FAST[f]
    G, TH, PH, LUT = genome(1.0); N = GRID['N']; cue, bg = Q.Q32(GRID['cue']), Q.Q32(GRID['bg']); ntrain = GRID['NTRAIN']
    role, Wc, w, U, E, sc = Q.birth(s, seed, G, N); pres = s % 2
    out = np.zeros(18, np.int64); dwo = np.zeros((2, 5), np.int64); gc = np.zeros(3, np.int64); ybd = np.zeros(3, np.int64); gst = np.zeros(4, np.int64)
    mem = np.zeros(3, np.int64); ms = np.zeros((3, 2, Q.KMAX), np.int64); tf = np.array([tfS, b, 0, 0], np.int64)
    P = {}; rec = []; nerase = {'train': 0}

    def probe(st, tag, d):
        w_, U_, E_, sc_, tf_ = st; res = np.zeros(4, np.int64)
        Q.probe(s, seed, G, TH, PH, LUT, N, cue, bg, role, Wc, w_, U_, E_, sc_, pres, 1, 50_000_000 + d * 10_000, GRID['rep'], res, X_RG, tf_)
        P[tag] = (int(res[0]) + int(res[1])) / 20 - .5

    def ep(st, cue_, cons, dly):
        w_, U_, E_, sc_, tf_ = st
        ctx = Q.rng32(seed, s, sc_[9] + 1, 8_000_000) % 2; kcp = np.zeros(Q.KMAX, np.int64)
        Q.episode(s, seed, G, TH, PH, LUT, N, cue_, bg, role, Wc, w_, U_, E_, sc_, ctx, pres, cons, 0, pl, 0, kcp, out,
                  GRID['Tn'], 15, 31, 0, dwo, 0, 1, gm, 1, 1, 0, gc, X_RG, ybd, dly, gst, mem, ms, tf_)
        return int(out[1])

    st = (w, U, E, sc, tf)
    probe(st, 'birth', -1)
    for t in range(ntrain):
        m = ep(st, cue, -1 if sched is None else int(sched[t]), 0); rec.append(m); nerase['train'] += m == 1
    probe(st, 0, 0); upd_train = int(gc[2])
    snap = tuple(x.copy() for x in st)
    for p in (GRID['PS'] if noisy else ()):     # non-contingent delay branches
        st2 = tuple(x.copy() for x in snap)
        for e in range(max(GRID['DS'])):
            cons = 1 if Q.rng32(seed, s, 60_000 + e, 8_100_000) < int(p * (1 << 32)) else 0
            ep(st2, 0, cons, 0)
        probe(st2, f'noisy{p}', 3000 + int(p * 100))
    for d in range(1, max(GRID['DS']) + 1):                       # quiet delay: bg only, no cue, no consequence window
        ep(st, 0, -1, 1)
        if d in GRID['DS']: probe(st, d, d)
    return dict(s=s, row=row, P=P, erases=nerase['train'], rec=rec, updates=upd_train, bias=[int(tf[2]), int(tf[3])])


def ms_(x): x = np.asarray(x, float); return f'{x.mean():+.3f}±{x.std(ddof=1) / np.sqrt(len(x)):.3f}'


def boot(a, b, n=4000):
    d = np.asarray(a, float) - np.asarray(b, float); r = np.random.default_rng(12345)
    m = [d[r.integers(0, len(d), len(d))].mean() for _ in range(n)]; return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def table(R):
    keys = ['birth', 0, 200, 1000] + [f'noisy{p}' for p in GRID['PS']]
    print(f"{'row':22s} {'erases':>7s} {'updates':>9s} " + ' '.join(f'{str(k):>13s}' for k in keys), flush=True)
    for a, V in R.items():
        V = list(V.values())
        print(f"{a:22s} {np.mean([v['erases'] for v in V]):7.1f} {np.mean([v['updates'] for v in V]):9.0f} " +
              ' '.join(ms_([v['P'][k] for v in V]) if k in V[0]['P'] else f"{'-':>13s}" for k in keys), flush=True)


def slim(R): return {a: [{k: v for k, v in r.items() if k != 'rec'} for r in R[a].values()] for a in R}


if __name__ == '__main__':
    from m1_layouts import host
    mode = sys.argv[1]; NP = int(os.environ.get('NPROC', 4))
    print('host', json.dumps(host()), flush=True)
    print('setup sha256', hashlib.sha256(open(__file__, 'rb').read() + open(os.path.join(HERE, 'dcr_body.py'), 'rb').read()).hexdigest(), flush=True)
    with Pool(NP) as pool:
        if mode == 'smoke':
            R = {}
            for a in ('A_S64_off', 'B_b1_none'): R[a] = {r['s']: r for r in pool.map(life, [(s, a, 999_000_000, 2, None, 1) for s in range(2)])}
            table(R); sys.exit()
        if mode == 'phase1':
            R = {}
            for a in ROWS:
                R[a] = {r['s']: r for r in pool.map(life, [(s, a, GRID['seed1'], GRID['S1'], None, 0) for s in range(GRID['S1'])])}
                table({a: R[a]})
            json.dump(slim(R), open(os.path.join(HERE, 'dcr5_phase1.json'), 'w'))
            print('--- PHASE 1'); table(R)
            d1 = lambda a: np.mean([v['P'][1000] for v in R[a].values()])
            picks = [max([a for a in R if a.startswith(pre)], key=d1) for pre in ('A_', 'B_', 'AB_')]
            json.dump(picks, open(os.path.join(HERE, 'dcr5_picks.json'), 'w')); print('PICKS', picks, flush=True)
        else:
            picks = json.load(open(os.path.join(HERE, 'dcr5_picks.json'))); R = {}; S2 = GRID['S2']
            for a in [f'ref_{f}' for f in FAST] + picks:
                R[a] = {r['s']: r for r in pool.map(life, [(s, a, GRID['seed2'], S2, None, a in picks) for s in range(S2)])}
                table({a: R[a]})
            for a in picks:
                R[a + '_yoked'] = {r['s']: r for r in pool.map(life, [(s, a, GRID['seed2'], S2, np.array(R[a][(s + 1) % S2]['rec'], np.int64), 0) for s in range(S2)])}
                table({a + '_yoked': R[a + '_yoked']})
            json.dump(slim(R), open(os.path.join(HERE, 'dcr5_phase2.json'), 'w'))
            print('--- PHASE 2'); table(R)
            win = None; best = -9
            for a in picks:
                c = [R[a][s]['P'][1000] for s in range(S2)]; y = [R[a + '_yoked'][s]['P'][1000] for s in range(S2)]
                lz = abs(np.mean([v['P'][1000] for v in R['ref_' + ROWS[a][0]].values()]))
                m, lo, hi = boot(c, y); ok = np.mean(c) >= .30 and m >= .25 and lo > 0 and lz <= .05
                print(f'{a}: D1000 {np.mean(c):+.3f}  cont-yoked {m:+.3f} CI [{lo:+.3f},{hi:+.3f}]  lesion |D1000| {lz:.3f}  ->', 'PASS' if ok else 'FAIL', flush=True)
                if ok and np.mean(c) > best: best, win = np.mean(c), a
            print('WINNER (moves on):', win if win else 'none passed; all rows are notes', flush=True)
