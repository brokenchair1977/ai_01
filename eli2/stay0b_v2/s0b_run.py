# STAY0b v2 (256 worlds, fresh seeds; v1 under-powered at 2.4 SE). STAY0b: does a daughter REBUILD the parent's learned organisation from the genome, or is it only carried by a state snapshot? (Mac, 12-10)
# Body = ../stay0a/s0_body.py with all switches off (no lesion, no brownout). Copies only; no food, no reward.
# The body is BUILT by birth(s, bseed) from the genome (wiring, line roles, initial weights) and LIVES on an experience stream eseed.
# python s0b_run.py smoke | full
import sys, os, json, hashlib, numpy as np
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'stay0a'))
import s0_body as Q
GRID = dict(bseed=77_000_037, eseed_parent=77_100_041, eseed_daughter=77_200_043, worlds=list(range(256)), ntr=1000, probe_every=100,
            probe_rep=10, cue=.3, bg=.02, N=25, laws=['TH7_asis', 'TH7_0'], Tn=60, dev_offset=10_000)
G, TH0, PH, LUT = Q.load(os.path.join(HERE, '..', 'genome.npz'))
def law(name):
    TH = TH0.copy()
    if name == 'TH7_0': TH[7] = 0
    return TH

def live(TH, s_body, s_exp, eseed, body, ntr, pres_map):
    """live ntr trials from a given body state; probes use the experience stream's counters. Returns probes and the body."""
    role, Wc, w, U, E, sc = body; N = GRID['N']; cue, bg = Q.Q32(GRID['cue']), Q.Q32(GRID['bg'])
    out = np.zeros(18, np.int64); dwo = np.zeros((2, 5), np.int64); P = []; acts = np.zeros(ntr, np.int64)
    for tr in range(ntr):
        if tr % GRID['probe_every'] == 0:
            row = [tr]
            for cl in (0, 1):
                res = np.zeros(4, np.int64)
                Q.probe(s_exp, eseed, G, TH, PH, LUT, N, cue, bg, role, Wc, w, U, E, sc, pres_map, cl, 50_000_000 + tr * 1000_000, GRID['probe_rep'], res)
                row += [int(x) for x in res]
            P.append(row)
        ctx = Q.rng32(eseed, s_exp, sc[9] + 1, 8_000_000) % 2; kcp = np.zeros(Q.KMAX, np.int64)
        Q.episode(s_exp, eseed, G, TH, PH, LUT, N, cue, bg, role, Wc, w, U, E, sc, ctx, pres_map, -1, 0, 1, 0, kcp, out, GRID['Tn'], 15, 31, 0, dwo, 0, 1)
        acts[tr] = out[0]
    return P, (role, Wc, w, U, E, sc), acts

def job(a):
    s, lw = a; TH = law(lw); bs, ep, ed, ntr = GRID['bseed'], GRID['eseed_parent'], GRID['eseed_daughter'], GRID['ntr']; pm = s % 2
    newborn = lambda dev: Q.birth(dev, bs, G, GRID['N'])
    R = {}
    Pp, parent, _ = live(TH, s, s, ep, newborn(s), ntr, pm); R['parent'] = Pp
    snap = tuple(x.copy() for x in parent)
    # D1 snapshot daughter: the parent's full state (wiring, weights, transient state) copied, then living its own experience
    R['snapshot'] = live(TH, s, s, ed, snap, ntr, pm)[0]
    # D2 rebuilt daughter: birth() from the same genome with the SAME development seed, then its own experience
    R['rebuilt_samedev'] = live(TH, s, s, ed, newborn(s), ntr, pm)[0]
    # D3 rebuilt daughter: same genome, NEW development seed (different wiring and line roles), own experience
    R['rebuilt_newdev'] = live(TH, s + GRID['dev_offset'], s, ed, newborn(s + GRID['dev_offset']), ntr, pm)[0]
    # D4 rebuilt, learning OFF (what development alone gives)
    R['rebuilt_off'] = []
    role, Wc, w, U, E, sc = newborn(s)
    for tr in range(0, ntr, GRID['probe_every']):
        row = [tr]
        for cl in (0, 1):
            res = np.zeros(4, np.int64)
            Q.probe(s, ed, G, TH, PH, LUT, GRID['N'], Q.Q32(GRID['cue']), Q.Q32(GRID['bg']), role, Wc, w, U, E, sc, pm, cl, 50_000_000 + tr * 1000_000, GRID['probe_rep'], res)
            row += [int(x) for x in res]
        R['rebuilt_off'].append(row)
    return dict(s=s, law=lw, R=R)

if __name__ == '__main__':
    cmd = sys.argv[1]
    print('setup sha256', hashlib.sha256(open(__file__, 'rb').read() + open(os.path.join(HERE, '..', 'stay0a', 's0_body.py'), 'rb').read()).hexdigest(), flush=True)
    if cmd == 'smoke':
        h = hashlib.sha256(); GRID['ntr'] = 200
        for s in (0, 1):
            for lw in GRID['laws']: h.update(json.dumps(job((s, lw))).encode())
        print('smoke hash', h.hexdigest())
    elif cmd == 'full':
        jobs = [(s, lw) for lw in GRID['laws'] for s in GRID['worlds']]
        with Pool(int(os.environ.get('NPROC', 12))) as pool: R = pool.map(job, jobs, chunksize=1)
        json.dump(dict(grid=GRID, results=R), open(os.path.join(HERE, 's0b2_full.json'), 'w'))
        print('wrote s0b2_full.json', hashlib.sha256(open(os.path.join(HERE, 's0b2_full.json'), 'rb').read()).hexdigest())
