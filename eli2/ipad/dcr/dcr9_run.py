# DCR rung 9 RECONSOLIDATION (chat 14 GO 12-11): at an erase, locked contacts whose cell was active in t<25 (reactivated) unlock; route (a)
# then rewrites and relocks the chosen output's coincident contacts. Seeds 134M, S=32. PASS (non-vacuous, fixed): D10000 >= +.40 quiet AND
# p .05, AND new_full >= ref new_full - .05. Built from dcr8_run.py.
# DCR rung 8 PNN LOCK (chat 14 / Brian 12-11: memory must persist in the body itself). Small first: S=32, seeds 133M, fast layer act, route (a) S32.
# Each contact has a lock, set when a route (a) erase writes it. A locked contact ignores fast plasticity (the only drift source);
# only a later erase can rewrite it. Rows: ref (no lock) | PNN permanent | PNN leaks after N in {1000, 10000} episodes with no erase write.
# Delays from the D0 state, 10000 episodes each: quiet (bg only) | noisy p .05 | noisy p .20 (cue 0, erase with prob p). Probes at 1000 and 10000.
# NEW ITEM from the D0 state: the world's preserving output flips; 1000 training episodes, then probe for the new item.
#   new_fast: route (a) off (fast layer alone learns it, around the locks); new_full: route (a) on.
# PASS (pre-registered): D10000 >= +.40 for quiet AND p .05, AND new_fast >= ref new_fast - .03.
import sys, os, json, hashlib, numpy as np
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'machine'))
import dcr_body as Q
from dcr_run import genome, X_RG
GRID = dict(seed=134_000_000, S=32, NTRAIN=1000, DEL=10000, PR=(1000, 10000), PS=(0, .05, .20), NEW=1000, rep=10, cue=.3, bg=.02, N=25, Tn=60, tfS=32)
ROWS = {'ref': (0, 0), 'pnn_perm': (-1, 0), 'pnn_perm_recon': (-1, 1), 'pnn_N10000_recon': (10000, 1)}


def life(args):
    s, row, seed = args
    G, TH, PH, LUT = genome(1.0); N = GRID['N']; cue, bg = Q.Q32(GRID['cue']), Q.Q32(GRID['bg'])
    role, Wc, w, U, E, sc = Q.birth(s, seed, G, N); pres = s % 2
    gc = np.zeros(3, np.int64); P = {}; ne = 0
    tf = np.array([GRID['tfS'], 0, 0, 0, 0, 0, 0, ROWS[row][0], ROWS[row][1]], np.int64); lkb = np.zeros((2, Q.KMAX), np.int64)

    def probe(st, tag, d, po):
        w_, U_, E_, sc_, tf_, lk_ = st; res = np.zeros(4, np.int64)
        Q.probe(s, seed, G, TH, PH, LUT, N, cue, bg, role, Wc, w_, U_, E_, sc_, po, 1, 50_000_000 + d * 10_000, GRID['rep'], res, X_RG, tf_)
        P[tag] = (int(res[0]) + int(res[1])) / 20 - .5

    def ep(st, cue_, cons, dly, po):
        w_, U_, E_, sc_, tf_, lk_ = st
        ctx = Q.rng32(seed, s, sc_[9] + 1, 8_000_000) % 2; kcp = np.zeros(Q.KMAX, np.int64); out = np.zeros(18, np.int64); dwo = np.zeros((2, 5), np.int64)
        Q.episode(s, seed, G, TH, PH, LUT, N, cue_, bg, role, Wc, w_, U_, E_, sc_, ctx, po, cons, 0, 1, 0, kcp, out, GRID['Tn'], 15, 31, 0, dwo, 0, 1, 3, 1, 1, 0, gc,
                  X_RG, np.zeros(3, np.int64), dly, np.zeros(4, np.int64), np.zeros(3, np.int64), np.zeros((3, 2, Q.KMAX), np.int64), tf_, w_.copy(), lk_)
        return int(out[1])
    st = (w, U, E, sc, tf, lkb)
    for t in range(GRID['NTRAIN']): ne += ep(st, cue, -1, 0, pres) == 1
    probe(st, 'D0', 0, pres); P['locked'] = int((lkb > 0).sum())
    for p in GRID['PS']:
        s2 = tuple(x.copy() for x in st)
        for e in range(1, GRID['DEL'] + 1):
            if p == 0: ep(s2, 0, -1, 1, pres)
            else: ep(s2, 0, 1 if Q.rng32(seed, s, 70_000 + e, 8_100_000) < int(p * (1 << 32)) else 0, 0, pres)
            if e in GRID['PR']: probe(s2, f'p{p}_D{e}', e + int(p * 100) * 100_000, pres)
        P[f'p{p}_locked'] = int((s2[5] > 0).sum())
    for kind, tS in (('new_fast', 0), ('new_full', GRID['tfS'])):
        s2 = tuple(x.copy() for x in st); s2[4][0] = tS
        for t in range(GRID['NEW']): ep(s2, cue, -1, 0, 1 - pres)
        probe(s2, kind, 900_000 + tS, 1 - pres)
    return dict(s=s, row=row, P=P, erases=ne)


if __name__ == '__main__':
    from m1_layouts import host
    print('host', json.dumps(host()), flush=True)
    print('setup sha256', hashlib.sha256(open(__file__, 'rb').read() + open(os.path.join(HERE, 'dcr_body.py'), 'rb').read()).hexdigest(), flush=True)
    with Pool(int(os.environ.get('NPROC', 4))) as pool:
        R = {a: pool.map(life, [(s, a, GRID['seed']) for s in range(GRID['S'])]) for a in ROWS}
    json.dump(R, open(os.path.join(HERE, 'dcr9_result.json'), 'w'))
    keys = ['D0'] + [f'p{p}_D{d}' for p in GRID['PS'] for d in GRID['PR']] + ['new_fast', 'new_full']
    m = lambda a, k: float(np.mean([v['P'][k] for v in R[a]])); se = lambda a, k: float(np.std([v['P'][k] for v in R[a]], ddof=1) / np.sqrt(GRID['S']))
    for a in R:
        print(f"{a:11s} erases {np.mean([v['erases'] for v in R[a]]):5.1f} locked {np.mean([v['P']['locked'] for v in R[a]]):6.1f} | " + '  '.join(f'{k} {m(a, k):+.3f}±{se(a, k):.3f}' for k in keys), flush=True)
    for a in list(ROWS)[1:]:
        ok = m(a, 'p0_D10000') >= .40 and m(a, 'p0.05_D10000') >= .40 and m(a, 'new_full') >= m('ref', 'new_full') - .05
        print(a, 'PASS' if ok else 'FAIL', flush=True)
