# EQ3 mechanism harness (Mac design, 12-10). GRID IS FROZEN below; setup fingerprint = sha256(eq3_run.py + eq3_body.py).
# python eq3_run.py eq2check -> EQ2 smoke procedure through the EQ3 body at base switches; MUST print EQ2 smoke 5a309b7f...
# python eq3_run.py smoke    -> 2 worlds x 200 trials over every EQ3 arm type; prints the EQ3 smoke hash (must match on every machine)
# python eq3_run.py full     -> frozen grid; writes eq3_full.json
# Copies only. No food, no reward, no budget anywhere in this test (see PROTOCOL_EQ3.md).
import sys, os, json, hashlib, numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eq3_body as Q
HERE = os.path.dirname(os.path.abspath(__file__))
W_D, W_C, W_G, W_P, W_R = 1, 2, 4, 8, 16
GRID = dict(seed=73_000_013, worlds=list(range(128)), ntr=2000, reversal_at=1000, probe_every=100, probe_rep=10,
            cue=.3, bg=.02, N=25, laws=['TH7_asis', 'TH7_0'], Tn=80,
            # timing arms: same episode length (80) and the same per-tick input draws in every arm; only WHEN the 9 P-lines get +cue moves.
            timing={'none': (0, 35), 'early': (1, 35), 'late': (1, 55)},
            # mechanism arms (master only, plus their own learn-off is the shared learn_off): plasticity in ONE window, or E zeroed at t25
            mech={'early': ['D', 'C', 'P', 'R', 'ez'], 'late': ['D', 'C', 'G', 'P', 'R', 'ez'], 'none': ['D', 'C', 'R', 'ez']})
MASK = dict(D=W_D, C=W_C, G=W_G, P=W_P, R=W_R)
G, TH0, PH, LUT = Q.load(os.path.join(HERE, '..', 'genome.npz'))
def law(name):
    TH = TH0.copy()
    if name == 'TH7_0': TH[7] = 0
    return TH

def decod(X, y):
    X = X.astype(float); acc = 0
    for i in range(len(y)):
        m = np.ones(len(y), bool); m[i] = False
        c0 = X[m & (y == 0)].mean(0); c1 = X[m & (y == 1)].mean(0)
        acc += (np.sum((X[i] - c1) ** 2) < np.sum((X[i] - c0) ** 2)) == (y[i] == 1)
    return acc / len(y)

def life(s, lawname, pert, plast, cons_seq, ntr, Tn, pstart, winmask=31, ez=0, seed=None, probes=True):
    TH = law(lawname); N = GRID['N']; cue, bg = Q.Q32(GRID['cue']), Q.Q32(GRID['bg']); seed = GRID['seed'] if seed is None else seed
    role, Wc, w, U, E, sc = Q.birth(s, seed, G, N)
    base_map = s % 2
    acts = np.zeros(ntr, np.int64); modes = np.zeros(ntr, np.int64); ctxs = np.zeros(ntr, np.int64); ties = np.zeros(ntr, np.int64)
    hp = np.zeros((ntr, 2), np.int64); ev = np.zeros(ntr, np.int64); KCP = np.zeros((ntr, Q.KMAX), np.int16)
    X = np.zeros((ntr, 10), np.int64); DW = np.zeros((ntr, 5), np.int64)       # X: out[8..17]; DW: chosen-minus-unchosen applied dw per window
    out = np.zeros(18, np.int64); P = []
    for tr in range(ntr):
        pres = base_map ^ (1 if tr >= GRID['reversal_at'] else 0)
        if probes and tr % GRID['probe_every'] == 0:
            row = [tr]
            for cl in (0, 1, 2):
                res = np.zeros(4, np.int64)
                Q.probe(s, seed, G, TH, PH, LUT, N, cue, bg, role, Wc, w, U, E, sc, pres, cl, 50_000_000 + tr * 1000_000, GRID['probe_rep'], res)
                row += [int(x) for x in res]
            P.append(row)
        ctx = Q.rng32(seed, s, sc[9] + 1, 8_000_000) % 2
        kcp = np.zeros(Q.KMAX, np.int64); dwo = np.zeros((2, 5), np.int64); ci = -1 if cons_seq is None else int(cons_seq[tr])
        Q.episode(s, seed, G, TH, PH, LUT, N, cue, bg, role, Wc, w, U, E, sc, ctx, pres, ci, pert, plast, 0, kcp, out, Tn, pstart, winmask, ez, dwo)
        acts[tr], modes[tr], ctxs[tr] = out[0], out[1], ctx; hp[tr] = out[4], out[5]; ev[tr] = out[6]; KCP[tr] = kcp; ties[tr] = out[7]
        X[tr] = out[8:18]; DW[tr] = dwo[out[0]] - dwo[1 - out[0]]
    return dict(ties=ties, acts=acts, modes=modes, ctxs=ctxs, hp=hp, ev=ev, KCP=KCP, P=np.array(P), w=w, sc=sc, X=X, DW=DW)

def summarise(L, ntr):
    blocks = []
    for b0 in range(0, ntr, 100):
        sl = slice(b0, b0 + 100); md = L['modes'][sl]; d = dict(b=b0, preserve=float(1 - md.mean()), decod=float(decod(L['KCP'][sl], L['ctxs'][sl])),
                 hdrop=float((L['hp'][sl, 0] - L['hp'][sl, 1]).mean() / 65536), ev=float(L['ev'][sl].mean()), ties=float(L['ties'][sl].mean()),
                 act1=float(L['acts'][sl].mean()))
        for m, nm in ((0, 'pres'), (1, 'erase')):          # per consequence: mean chosen-minus-unchosen dw per window, pre-delivery logs
            sel = md == m; d['n_' + nm] = int(sel.sum())
            d['dw_' + nm] = (L['DW'][sl][sel].mean(0) / 65536).tolist() if sel.any() else None
            d['x_' + nm] = (L['X'][sl][sel].mean(0)).tolist() if sel.any() else None
        blocks.append(d)
    return dict(blocks=blocks, probes=L['P'].tolist(), wmean=[float(L['w'][j].mean() / 65536) for j in range(2)])

def job(a):
    s, lw, arm = a; ntr, Tn = GRID['ntr'], GRID['Tn']; pert, ps = GRID['timing'][arm]; R = {}
    M = life(s, lw, pert, 1, None, ntr, Tn, ps); R['master'] = summarise(M, ntr)
    Pm = life(s + 1000, lw, pert, 1, None, ntr, Tn, ps)                      # partner master (EQ2 yoke design)
    R['yoked'] = summarise(life(s, lw, pert, 1, Pm['modes'], ntr, Tn, ps), ntr)
    R['learn_off'] = summarise(life(s, lw, pert, 0, None, ntr, Tn, ps), ntr)
    for m in GRID['mech'][arm]:
        R['only_' + m if m != 'ez' else 'ez25'] = summarise(life(s, lw, pert, 1, None, ntr, Tn, ps, 31 if m == 'ez' else MASK[m], 1 if m == 'ez' else 0), ntr)
    return dict(s=s, law=lw, arm=arm, R=R)

def statehash(L):
    return hashlib.sha256(L['w'].tobytes() + L['sc'].tobytes() + L['acts'].tobytes() + L['modes'].tobytes() + L['P'].astype(np.int64).tobytes()).hexdigest()

if __name__ == '__main__':
    cmd = sys.argv[1]
    print('setup sha256', hashlib.sha256(open(__file__, 'rb').read() + open(os.path.join(HERE, 'eq3_body.py'), 'rb').read()).hexdigest(), flush=True)
    if cmd == 'eq2check':                                 # EQ2 smoke, EQ2 seed, EQ2 episode (60 ticks, pert 35), all switches at base
        h = hashlib.sha256()
        for s in (0, 1):
            for lw in GRID['laws']:
                h.update(statehash(life(s, lw, 1, 1, None, 200, 60, 35, seed=72_000_011)).encode())
        print('EQ2 smoke via EQ3 body', h.hexdigest(), '(EQ2: 5a309b7f7d6efdba15ccf2bd3663a355bd9ae9f18d2363bed6d96dffdacd81c8)')
    elif cmd == 'smoke':
        h = hashlib.sha256()
        for s in (0, 1):
            for lw in GRID['laws']:
                for arm, (pert, ps) in GRID['timing'].items():
                    L = life(s, lw, pert, 1, None, 200, GRID['Tn'], ps); h.update(statehash(L).encode()); h.update(L['DW'].tobytes() + L['X'].tobytes())
                L = life(s, lw, 1, 1, None, 200, GRID['Tn'], 55, W_G); h.update(statehash(L).encode())
                L = life(s, lw, 1, 1, None, 200, GRID['Tn'], 35, 31, 1); h.update(statehash(L).encode())
        print('smoke hash', h.hexdigest())
    elif cmd == 'full':
        jobs = [(s, lw, arm) for lw in GRID['laws'] for arm in GRID['timing'] for s in GRID['worlds']]
        with Pool(int(os.environ.get('NPROC', 16))) as pool: R = pool.map(job, jobs, chunksize=1)
        json.dump(dict(grid=GRID, results=R), open(os.path.join(HERE, 'eq3_full.json'), 'w'))
        print('wrote eq3_full.json', hashlib.sha256(open(os.path.join(HERE, 'eq3_full.json'), 'rb').read()).hexdigest())
