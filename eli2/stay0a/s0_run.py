# STAY0a: does ONE body repair or retain responsive organisation after a lesion and/or a finite budget (brownout)? (Mac, 12-10)
# Frozen grid below; setup fingerprint = sha256(s0_run.py + s0_body.py). Copies only; no food, no reward, no score read by the body.
# python s0_run.py offcheck -> EQ2 smoke procedure through this body with all switches off; MUST print EQ2's 5a309b7f...
# python s0_run.py smoke    -> 2 worlds x 300 trials over every arm; prints the STAY0a smoke hash
# python s0_run.py full     -> writes s0_full.json
import sys, os, json, hashlib, numpy as np
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'equalcost3'))
import s0_body as Q
GRID = dict(seed=75_000_019, worlds=list(range(64)), ntr=2000, event_at=1000, probe_every=100, probe_rep=10, cue=.3, bg=.02, N=25,
            laws=['TH7_asis', 'TH7_0'], Tn=60, lesion_frac=.3, skip=.25,
            # arm: (lesion at event_at, brownout from event_at, repair after event_at). repair False = plasticity AND homeostasis off.
            arms={'intact': (0, 0, 1), 'intact_frozen': (0, 0, 0), 'lesion': (1, 0, 1), 'lesion_frozen': (1, 0, 0),
                  'brown': (0, 1, 1), 'brown_frozen': (0, 1, 0), 'lesion_brown': (1, 1, 1), 'lesion_brown_frozen': (1, 1, 0)})
GEN = os.path.join(HERE, '..', 'genome.npz')
G, TH0, PH, LUT = Q.load(GEN)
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

def life(s, lawname, ntr, lesion=0, brown=0, repair=1, event_at=None, seed=None, Tn=None, pstart=15, pert=0, rev=None, probes=True):
    """pstart=15 with pert=0: no perturbation exists; kcp counts layer spikes t15-29, AFTER the cue (no cue input) = the layer's held context."""
    TH = law(lawname); N = GRID['N']; cue, bg = Q.Q32(GRID['cue']), Q.Q32(GRID['bg']); seed = GRID['seed'] if seed is None else seed
    Tn = GRID['Tn'] if Tn is None else Tn; ev_at = GRID['event_at'] if event_at is None else event_at
    role, Wc, w, U, E, sc = Q.birth(s, seed, G, N)
    base_map = s % 2
    acts = np.zeros(ntr, np.int64); modes = np.zeros(ntr, np.int64); ctxs = np.zeros(ntr, np.int64); KCP = np.zeros((ntr, Q.KMAX), np.int16)
    out = np.zeros(18, np.int64); P = []; dwo = np.zeros((2, 5), np.int64); lost = 0
    for tr in range(ntr):
        if tr == ev_at and lesion:
            for k in range(Q.KMAX):
                if Q.rng32(seed, s, 0, 9_500_000 + k) < Q.Q32(GRID['lesion_frac']):
                    Wc[k, :] = 0; w[:, k] = 0; U[:, k] = 0; E[:, k] = 0; lost += 1
        after = tr >= ev_at
        plast, homeo = (1, 1) if (not after or repair) else (0, 0)
        skipq = Q.Q32(GRID['skip']) if (after and brown) else 0
        pres = base_map ^ (1 if (rev is not None and tr >= rev) else 0)
        if probes and tr % GRID['probe_every'] == 0:
            row = [tr]
            for cl in (0, 1):
                res = np.zeros(4, np.int64)
                Q.probe(s, seed, G, TH, PH, LUT, N, cue, bg, role, Wc, w, U, E, sc, pres, cl, 50_000_000 + tr * 1000_000, GRID['probe_rep'], res)
                row += [int(x) for x in res]
            P.append(row)
        ctx = Q.rng32(seed, s, sc[9] + 1, 8_000_000) % 2
        kcp = np.zeros(Q.KMAX, np.int64)
        Q.episode(s, seed, G, TH, PH, LUT, N, cue, bg, role, Wc, w, U, E, sc, ctx, pres, -1, pert, plast, 0, kcp, out, Tn, pstart, 31, 0, dwo, skipq, homeo)
        acts[tr], modes[tr], ctxs[tr] = out[0], out[1], ctx; KCP[tr] = kcp
    return dict(acts=acts, modes=modes, ctxs=ctxs, KCP=KCP, P=np.array(P), w=w, sc=sc, U=U, lost=lost)

def summarise(L, ntr):
    blocks = [dict(b=b0, decod=float(decod(L['KCP'][b0:b0 + 100], L['ctxs'][b0:b0 + 100])), act1=float(L['acts'][b0:b0 + 100].mean()),
                   spikes=float(L['KCP'][b0:b0 + 100].sum(1).mean())) for b0 in range(0, ntr, 100)]
    return dict(blocks=blocks, probes=L['P'].tolist(), lost=L['lost'], wmean=[float(L['w'][j].mean() / 65536) for j in range(2)],
                dth_mean=float(L['U'][1].mean() / 65536))

def job(a):
    s, lw = a; R = {}
    for arm, (les, br, rep) in GRID['arms'].items():
        R[arm] = summarise(life(s, lw, GRID['ntr'], les, br, rep), GRID['ntr'])
    return dict(s=s, law=lw, R=R)

def statehash(L):
    return hashlib.sha256(L['w'].tobytes() + L['sc'].tobytes() + L['acts'].tobytes() + L['modes'].tobytes() + L['P'].astype(np.int64).tobytes()).hexdigest()

if __name__ == '__main__':
    cmd = sys.argv[1]
    print('setup sha256', hashlib.sha256(open(__file__, 'rb').read() + open(os.path.join(HERE, 's0_body.py'), 'rb').read()).hexdigest(), flush=True)
    if cmd == 'offcheck':        # EQ2 smoke: seed 72_000_011, 60 ticks, perturbation on at 35, reversal at 1000 (>200), probes cl 0,1,2 -> needs EQ2's probe rows
        import eq3_run as E3     # the EQ3 harness's EQ2 check, rerun through THIS body by swapping the module
        class Shim:                        # EQ3's harness calls episode() without the 2 new switches: pass them OFF (skipq 0, homeo 1)
            birth, probe, rng32, Q32, KMAX, load = Q.birth, Q.probe, Q.rng32, Q.Q32, Q.KMAX, Q.load
            @staticmethod
            def episode(*a): Q.episode(*a, 0, 1)
        E3.Q = Shim
        h = hashlib.sha256()
        for s in (0, 1):
            for lw in E3.GRID['laws']:
                h.update(E3.statehash(E3.life(s, lw, 1, 1, None, 200, 60, 35, seed=72_000_011)).encode())
        print('EQ2 smoke via STAY0a body', h.hexdigest(), '(EQ2: 5a309b7f7d6efdba15ccf2bd3663a355bd9ae9f18d2363bed6d96dffdacd81c8)')
    elif cmd == 'smoke':
        h = hashlib.sha256()
        for s in (0, 1):
            for lw in GRID['laws']:
                for arm, (les, br, rep) in GRID['arms'].items():
                    h.update(statehash(life(s, lw, 300, les, br, rep, event_at=150)).encode())
        print('smoke hash', h.hexdigest())
    elif cmd == 'full':
        jobs = [(s, lw) for lw in GRID['laws'] for s in GRID['worlds']]
        with Pool(int(os.environ.get('NPROC', 12))) as pool: R = pool.map(job, jobs, chunksize=1)
        json.dump(dict(grid=GRID, results=R), open(os.path.join(HERE, 's0_full.json'), 'w'))
        print('wrote s0_full.json', hashlib.sha256(open(os.path.join(HERE, 's0_full.json'), 'rb').read()).hexdigest())
