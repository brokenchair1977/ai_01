# Equal-cost test harness. GRID IS FROZEN in GRID below (sha256 of this file = the setup fingerprint).
# python eq_run.py smoke   -> 2 worlds x 200 trials, prints smoke hash (must match on every machine)
# python eq_run.py calib   -> forced-exposure calibration (plast off): input spikes, h wipe, later work per action
# python eq_run.py full    -> the frozen grid; writes eq_full.json
import sys, os, json, hashlib, numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eq_body as Q
HERE = os.path.dirname(os.path.abspath(__file__))
GRID = dict(seed=73_000_013, worlds=list(range(64)), ntr=2000, reversal_at=1000, probe_every=100, probe_rep=10,
            cue=.3, bg=.02, N=25, laws=['TH7_0', 'RG_TH7_0'], pert=[0, 1], conds=['master', 'yoked', 'learn_off'])
G, TH0, PH, LUT = Q.load(os.path.join(HERE, '..', 'genome.npz'))
G_RG = np.append(G.copy(), [0, 0]); G_RG[18], G_RG[19], G_RG[20], G_RG[23], G_RG[24] = 98304, 65208, 49152, 32768, 65536
def gen(name): return G_RG if name.startswith('RG') else G
def law(name):
    TH = TH0.copy()
    if name.endswith('TH7_0'): TH[7] = 0
    return TH

def decod(X, y):
    """analysis only: leave-one-out nearest-centroid accuracy of context from perturbation-window layer spikes"""
    X = X.astype(float); acc = 0
    for i in range(len(y)):
        m = np.ones(len(y), bool); m[i] = False
        c0 = X[m & (y == 0)].mean(0); c1 = X[m & (y == 1)].mean(0)
        acc += (np.sum((X[i] - c1) ** 2) < np.sum((X[i] - c0) ** 2)) == (y[i] == 1)
    return acc / len(y)

def life(s, lawname, pert, plast, cons_seq, ntr, probes=True):
    TH = law(lawname); Gx = gen(lawname); N = GRID['N']; cue, bg = Q.Q32(GRID['cue']), Q.Q32(GRID['bg']); seed = GRID['seed']
    role, Wc, w, U, E, sc = Q.birth(s, seed, Gx, N)
    base_map = s % 2
    acts = np.zeros(ntr, np.int64); modes = np.zeros(ntr, np.int64); ctxs = np.zeros(ntr, np.int64)
    hp = np.zeros((ntr, 2), np.int64); ev = np.zeros(ntr, np.int64); KCP = np.zeros((ntr, Q.KMAX), np.int16)
    out = np.zeros(8, np.int64); P = []; ties = np.zeros(ntr, np.int64)
    for tr in range(ntr):
        pres = base_map ^ (1 if tr >= GRID['reversal_at'] else 0)
        if probes and tr % GRID['probe_every'] == 0:
            row = [tr]
            for cl in (0, 1, 2):
                res = np.zeros(4, np.int64)
                Q.probe(s, seed, Gx, TH, PH, LUT, N, cue, bg, role, Wc, w, U, E, sc, pres, cl, 50_000_000 + tr * 1000_000, GRID['probe_rep'], res)
                row += [int(x) for x in res]
            P.append(row)
        ctx = Q.rng32(seed, s, sc[9] + 1, 8_000_000) % 2
        kcp = np.zeros(Q.KMAX, np.int64); ci = -1 if cons_seq is None else int(cons_seq[tr])
        Q.episode(s, seed, Gx, TH, PH, LUT, N, cue, bg, role, Wc, w, U, E, sc, ctx, pres, ci, pert, plast, 0, kcp, out)
        acts[tr], modes[tr], ctxs[tr] = out[0], out[1], ctx; hp[tr] = out[4], out[5]; ev[tr] = out[6]; KCP[tr] = kcp; ties[tr] = out[7]
    return dict(ties=ties, acts=acts, modes=modes, ctxs=ctxs, hp=hp, ev=ev, KCP=KCP, P=np.array(P), w=w, sc=sc)

def summarise(L, ntr):
    pres_rate = 1 - L['modes'].mean()                         # fraction of trials whose own consequence was PRESERVE
    blocks = []
    for b0 in range(0, ntr, 100):
        sl = slice(b0, b0 + 100)
        blocks.append(dict(b=b0, preserve=float(1 - L['modes'][sl].mean()), decod=float(decod(L['KCP'][sl], L['ctxs'][sl])),
                           hdrop=float((L['hp'][sl, 0] - L['hp'][sl, 1]).mean() / 65536), ev=float(L['ev'][sl].mean()), ties=float(L['ties'][sl].mean()), act1=float(L['acts'][sl].mean())))
    return dict(blocks=blocks, probes=L['P'].tolist(), wmean=[float(L['w'][j].mean() / 65536) for j in range(2)])

def job(a):
    s, lw, pert = a; ntr = GRID['ntr']; R = {}
    M = life(s, lw, pert, 1, None, ntr); R['master'] = summarise(M, ntr)
    # EQ2 yoke (Codex): the SAME body s with its own input stream, fed the consequence stream of a separately run partner master
    # (world s+1000, same label parity). Only the causal coupling between its own action and its consequence changes.
    Pm = life(s + 1000, lw, pert, 1, None, ntr)
    Y = life(s, lw, pert, 1, Pm['modes'], ntr); R['yoked'] = summarise(Y, ntr)
    O = life(s, lw, pert, 0, None, ntr); R['learn_off'] = summarise(O, ntr)
    return dict(s=s, law=lw, pert=pert, R=R)

def statehash(L):
    return hashlib.sha256(L['w'].tobytes() + L['sc'].tobytes() + L['acts'].tobytes() + L['modes'].tobytes() + L['P'].astype(np.int64).tobytes()).hexdigest()

if __name__ == '__main__':
    cmd = sys.argv[1]
    print('setup sha256', hashlib.sha256(open(__file__, 'rb').read() + open(os.path.join(HERE, 'eq_body.py'), 'rb').read()).hexdigest(), flush=True)
    if cmd == 'smoke':
        h = hashlib.sha256()
        for s in (0, 1):
            for lw in GRID['laws']:
                L = life(s, lw, 1, 1, None, 200); h.update(statehash(L).encode())
        print('smoke hash', h.hexdigest())
    elif cmd == 'calib':
        for lw in GRID['laws']:
            for forced in (0, 1):
                hd, ev, dc = [], [], []
                for s in range(8):
                    L = life(s, lw, 1, 0, np.full(400, forced), 400, probes=False)
                    hd.append((L['hp'][:, 0] - L['hp'][:, 1]).mean() / 65536); ev.append(L['ev'].mean()); dc.append(decod(L['KCP'][:200], L['ctxs'][:200]))
                print(f"{lw} forced {'ERASE' if forced else 'PRESERVE'}: 600 writes, 0 input spikes in window | plateau mass lost t25->35 {np.mean(hd):.2f} | work t25-59 (events) {np.mean(ev):.1f} | context decodable in perturbation window {np.mean(dc):.2f}", flush=True)
    elif cmd == 'full':
        jobs = [(s, lw, p) for lw in GRID['laws'] for p in GRID['pert'] for s in GRID['worlds']]
        with Pool(int(os.environ.get('NPROC', 16))) as pool: R = pool.map(job, jobs)
        json.dump(dict(grid=GRID, results=R), open(os.path.join(HERE, 'eq_full.json'), 'w'))
        print('wrote eq_full.json', hashlib.sha256(open(os.path.join(HERE, 'eq_full.json'), 'rb').read()).hexdigest())
