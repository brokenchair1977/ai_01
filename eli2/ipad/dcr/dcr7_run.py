# DCR rung 7 LOCK-IN (chat 14 12-11, small first): at an erase, R = reset w_fast to 0, C = consolidate (w_slow := w). Base H1000 + act
# (adopted working setting) and no-decay. Seeds 132M, S=64. Same pass rule as rung 6. Built from dcr6_run.py.
# DCR rung 6 (chat 14, 12-11): stop the fast layer inverting the route (a) memory in the quiet delay. Small first: S=64, seeds 129M.
# w = w_slow + w_fast. Route (a) writes w_slow only. SPLIT D: w_fast decays to 0 with half-life H in {10, 100} episodes.
# SPLIT B: w_fast bounded to +-X of w_slow, X in {w0/8, w0/2} (w0 = 1235), clamped at episode end.
# Each config runs twice: with route (a) S32 (the memory) and with S=0 (fast layer alone: its D0 gain on its own).
# PASS = D1000(route a) within .05 of A_S32_off (+.500) AND fast-only D0 >= its unsplit ref D0 - .03 (fast gain kept).
import sys, os, json, hashlib, numpy as np
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'machine'))
import dcr_body as Q
from dcr_run import genome, X_RG
GRID = dict(seed=132_000_000, S=64, NTRAIN=1000, DS=(0, 200, 1000), rep=10, cue=.3, bg=.02, N=25, Tn=60)
FAST = {'act': (3, 1)}
SPL = {'nosplit': (0, 0, 0), 'H1000': (1, int(round(65536 * 2 ** (-1 / 1000))), 0), 'H1000_R': (1, int(round(65536 * 2 ** (-1 / 1000))), 1),
       'H1000_C': (1, int(round(65536 * 2 ** (-1 / 1000))), 2), 'nodecay_R': (1, 65536, 1), 'nodecay_C': (1, 65536, 2)}
ROWS = {f'{sp}_{f}_S{S}': (f, sp, S) for f in FAST for sp in SPL for S in (32, 0)}


def life(args):
    s, row, seed = args
    f, sp, tfS = ROWS[row]; gm, pl = FAST[f]; fm, fp, lk = SPL[sp]
    G, TH, PH, LUT = genome(1.0); N = GRID['N']; cue, bg = Q.Q32(GRID['cue']), Q.Q32(GRID['bg'])
    role, Wc, w, U, E, sc = Q.birth(s, seed, G, N); pres = s % 2; wsl = w.copy()
    out = np.zeros(18, np.int64); dwo = np.zeros((2, 5), np.int64); gc = np.zeros(3, np.int64); ybd = np.zeros(3, np.int64); gst = np.zeros(4, np.int64)
    mem = np.zeros(3, np.int64); ms = np.zeros((3, 2, Q.KMAX), np.int64); tf = np.array([tfS, 0, 0, 0, fm, fp, lk], np.int64)
    P = {}; ne = 0

    def probe(d):
        res = np.zeros(4, np.int64)
        Q.probe(s, seed, G, TH, PH, LUT, N, cue, bg, role, Wc, w, U, E, sc, pres, 1, 50_000_000 + d * 10_000, GRID['rep'], res, X_RG, tf)
        P[d] = (int(res[0]) + int(res[1])) / 20 - .5

    def ep(cue_, dly):
        ctx = Q.rng32(seed, s, sc[9] + 1, 8_000_000) % 2; kcp = np.zeros(Q.KMAX, np.int64)
        Q.episode(s, seed, G, TH, PH, LUT, N, cue_, bg, role, Wc, w, U, E, sc, ctx, pres, -1, 0, pl, 0, kcp, out,
                  GRID['Tn'], 15, 31, 0, dwo, 0, 1, gm, 1, 1, 0, gc, X_RG, ybd, dly, gst, mem, ms, tf, wsl)
        return int(out[1])
    for t in range(GRID['NTRAIN']): ne += ep(cue, 0) == 1
    probe(0)
    for d in range(1, max(GRID['DS']) + 1):
        ep(0, 1)
        if d in GRID['DS']: probe(d)
    return dict(s=s, row=row, P=P, erases=ne)


if __name__ == '__main__':
    from m1_layouts import host
    print('host', json.dumps(host()), flush=True)
    print('setup sha256', hashlib.sha256(open(__file__, 'rb').read() + open(os.path.join(HERE, 'dcr_body.py'), 'rb').read()).hexdigest(), flush=True)
    R = {}
    with Pool(int(os.environ.get('NPROC', 4))) as pool:
        for a in ROWS: R[a] = pool.map(life, [(s, a, GRID['seed']) for s in range(GRID['S'])])
    json.dump(R, open(os.path.join(HERE, 'dcr7_result.json'), 'w'))
    m = lambda a, d: float(np.mean([v['P'][d] for v in R[a]])); se = lambda a, d: float(np.std([v['P'][d] for v in R[a]], ddof=1) / np.sqrt(len(R[a])))
    print(f"{'row':20s} {'erases':>7s} " + ' '.join(f'{"D" + str(d):>13s}' for d in GRID['DS']))
    for a in R: print(f"{a:20s} {np.mean([v['erases'] for v in R[a]]):7.1f} " + ' '.join(f'{m(a, d):+.3f}±{se(a, d):.3f}' for d in GRID['DS']))
    for f in FAST:
        for sp in SPL:
            if sp == 'nosplit': continue
            ok = abs(m(f'{sp}_{f}_S32', 1000) - .5) <= .05 and m(f'{sp}_{f}_S0', 0) >= m(f'nosplit_{f}_S0', 0) - .03
            print(f'{sp}_{f}: D1000(a) {m(f"{sp}_{f}_S32", 1000):+.3f}  fast-only D0 {m(f"{sp}_{f}_S0", 0):+.3f} (ref {m(f"nosplit_{f}_S0", 0):+.3f}) ->', 'PASS' if ok else 'FAIL')
