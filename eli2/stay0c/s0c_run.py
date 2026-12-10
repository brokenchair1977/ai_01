# STAY0c THRUM small test (Mac 12-10). Brian: the thrum as an as-needed rhythm from the Queen/genome that times 'wire together, fire
# together', keeping programs out of the body. Derivation: this body is feed-forward (no recurrence), so OFFLINE replay is impossible
# here (next rung: recurrent/multi-tile body); ONLINE gating can help only if its timing correlates with informative moments, else it
# equals a smaller learning rate -> controls: random gate at matched duty, and eta scaled by the duty.
# Same world as STAY0a (EQ2 reward-free, TH7_0), lesion 30% at trial 1000, metric = learned BIAS on the cleared probe.
import sys, os, json, hashlib, numpy as np
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
REPO = os.path.join(HERE, '..')
GRID = dict(seed=78_000_049, worlds=list(range(int(os.environ.get('NW', 8)))), ntr=2000, event_at=1000, probe_every=100, probe_rep=10,
            cue=.3, bg=.02, N=25, Tn=60, lesion_frac=.3,
            gates={'none': (0, 1, 1, 0, 1.0), 'rhythm7': (1, 7, 2, 0, 1.0), 'rhythm60lock': (1, 60, 17, 0, 1.0),
                   'random286': (2, 1, 1, 0.286, 1.0), 'eta286': (0, 1, 1, 0, 0.286), 'activity': (3, 1, 1, 0, 1.0)},
            arms={'intact': (0, 1), 'lesion': (1, 1), 'lesion_frozen': (1, 0)})
if os.environ.get('GATESET') == 'big':                        # step 2 (after the 8-world pilot: activity gate duty .207 learned ~ ungated)
    GRID['seed'] = 78_100_051
    GRID['gates'] = {'none': (0, 1, 1, 0, 1.0), 'activity': (3, 1, 1, 0, 1.0), 'random207': (2, 1, 1, 0.207, 1.0),
                     'random300': (2, 1, 1, 0.300, 1.0), 'random450': (2, 1, 1, 0.450, 1.0), 'random600': (2, 1, 1, 0.600, 1.0), 'eta207': (0, 1, 1, 0, 0.207), 'rhythm60lock12': (1, 60, 12, 0, 1.0),
                     'rhythm60shift12': (1, 60, 12, 30, 1.0)}   # Codex: shifted phase (opens t30-41, after the choice). Check (60 trials): activity duty .20 -> 537k actual updates,
#   random .207 -> 267k, .30 -> 359k: matched DUTY is not matched UPDATES, so random .45/.60 bracket the activity gate's update count.
def life(a):
    s, gname, arm = a
    import s0c_body as Q
    G, TH, PH, LUT = Q.load(os.path.join(REPO, 'genome.npz')); TH = TH.copy(); TH[7] = 0; G = G.copy()
    gm, gP, gD, gq, es = GRID['gates'][gname]; G[22] = int(G[22] * es); gq = (Q.Q32(gq) if gq else 0) if gm == 2 else int(gq)
    lesion, repair = GRID['arms'][arm]; N = GRID['N']; cue, bg = Q.Q32(GRID['cue']), Q.Q32(GRID['bg']); seed = GRID['seed']
    role, Wc, w, U, E, sc = Q.birth(s, seed, G, N); pres = s % 2
    out = np.zeros(18, np.int64); dwo = np.zeros((2, 5), np.int64); gc = np.zeros(3, np.int64); P = []
    for tr in range(GRID['ntr']):
        if tr == GRID['event_at'] and lesion:
            for k in range(Q.KMAX):
                if Q.rng32(seed, s, 0, 9_500_000 + k) < Q.Q32(GRID['lesion_frac']): Wc[k, :] = 0; w[:, k] = 0; U[:, k] = 0; E[:, k] = 0
        after = tr >= GRID['event_at']; plast = 1 if (not after or repair) else 0
        if tr % GRID['probe_every'] == 0:
            res = np.zeros(4, np.int64)
            Q.probe(s, seed, G, TH, PH, LUT, N, cue, bg, role, Wc, w, U, E, sc, pres, 1, 50_000_000 + tr * 1000_000, GRID['probe_rep'], res)
            P.append([tr] + [int(x) for x in res])
        ctx = Q.rng32(seed, s, sc[9] + 1, 8_000_000) % 2; kcp = np.zeros(Q.KMAX, np.int64)
        Q.episode(s, seed, G, TH, PH, LUT, N, cue, bg, role, Wc, w, U, E, sc, ctx, pres, -1, 0, plast, 0, kcp, out, GRID['Tn'], 15, 31, 0, dwo, 0, plast,
                  gm, gP, gD, gq, gc)
    return dict(s=s, gate=gname, arm=arm, P=P, duty=float(gc[0] / max(gc[1], 1)), updates=int(gc[2]))
def bias(P, lo, hi): return float(np.mean([(p[1] + p[2]) / 20 - .5 for p in P if lo <= p[0] < hi]))
if __name__ == '__main__':
    print('setup sha256', hashlib.sha256(open(__file__, 'rb').read() + open(os.path.join(HERE, 's0c_body.py'), 'rb').read()).hexdigest(), flush=True)
    jobs = [(s, g, a) for g in GRID['gates'] for a in GRID['arms'] for s in GRID['worlds']]
    with Pool(int(os.environ.get('NPROC', 4))) as pool: R = pool.map(life, jobs, chunksize=1)
    json.dump(dict(grid=GRID, results=R), open(os.path.join(HERE, f"s0c_{os.environ.get('GATESET', 'pilot')}_{len(GRID['worlds'])}w.json"), 'w'))
    by = {(r['s'], r['gate'], r['arm']): r for r in R}; W = GRID['worlds']
    def ms(x): x = np.asarray(x); return f'{x.mean():+.3f}±{x.std(ddof=1) / np.sqrt(len(x)):.3f}'
    print(f"{'gate':15s} updates/life  duty   pre-learned  intact-post  lesion-post  frozen-post  repair(lesion-frozen)  hurt(intact-frozen)")
    for g in GRID['gates']:
        pre = [bias(by[(s, g, 'intact')]['P'], 500, 1000) for s in W]
        po = {a: [bias(by[(s, g, a)]['P'], 1500, 2000) for s in W] for a in GRID['arms']}
        print(f"{g:15s} {np.mean([by[(s, g, 'intact')]['updates'] for s in W]):11.0f}  {np.mean([by[(s, g, 'intact')]['duty'] for s in W]):.3f}  {ms(pre)}  {ms(po['intact'])}  {ms(po['lesion'])}  {ms(po['lesion_frozen'])}"
              f"  {ms(np.subtract(po['lesion'], po['lesion_frozen']))}  {ms(np.subtract(po['intact'], po['lesion_frozen']))}")
