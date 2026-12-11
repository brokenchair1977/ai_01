# LIVING TISSUE grid runner (Mac 12-11), built against eli2/ipad/growth/LIVING_TISSUE_GRID.md (frozen). Body: tis_body.py.
# Base = DCR5 winner A32_off: route (a) S=32, fast layer OFF (plastic 0, gmode 0). FIXED = full wiring, gr off (bit-exact dcr_body).
# W1 DCR: train 1000 -> probe D0; from D0: quiet delay (dly) to D1000 and D10000; noisy p .05/.20 10000 eps (forced erase w.p. p, cue 0);
#   FLIP: from D0 the preserving output swaps, 1000 more training, probe under the NEW pres (revision).
# W2 thermal stage 1 (thermo_run.py plant): in-range last 200 of 1000 steps; probe D0 and after 1000 idle eps.
# Logged: live, stable contacts and RAM bytes (live x 8) every 50 training eps; sprouts, prunes, erases.
# usage: python growth_run.py smoke | full     (env NPROC, S, SEED)
import sys, os, json, hashlib, numpy as np
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); IP = os.path.join(HERE, '..', '..', 'ipad')
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(IP, 'dcr')); sys.path.insert(0, os.path.join(IP, 'machine'))
import tis_body as Q
from dcr_run import genome, X_RG
GRID = dict(seed=140_000_000, seed2=141_000_000, S=32, NTRAIN=1000, rep=10, cue=.3, bg=.02, N=25, Tn=60, PS=(.05, .20), DQ=(1000, 10000), DN=10000, NFLIP=1000,
            TMIN=60, TMAX=80, TMID=70, COOL=(2, 8), IDLE=1000, START=.05)
BASE = dict(on=1, ksp=6, s0=8, u=1, P=24, L3=1, th=32, nst=10, L5=1, L6=1, w0=None, cap=64, smode=1, elig=1)   # v2 (frozen 12-11, picked on smoke seeds 999M)
def arm(**kw): d = dict(BASE); d.update(kw); return d
ARMS = {'FIXED': None}
for L3, nm in ((1, 'PRES'), (2, 'COIN')):
    ARMS[f'GROW_{nm}'] = arm(L3=L3); ARMS[f'{nm}_noStab'] = arm(L3=L3, L5=0)
    ARMS[f'{nm}_noComp'] = arm(L3=L3, P=-1); ARMS[f'{nm}_noInjury'] = arm(L3=L3, L6=0)
def setup(s, seed, a, G):
    N = GRID['N']; role, Wc, w, U, E, sc = Q.birth(s, seed, G, N); g = ARMS[a]
    gr = np.zeros(14, np.int64); ts = np.zeros((4, 2, Q.KMAX), np.int64); tsc = np.zeros(8, np.int64)
    if g is not None:
        gr[:] = [g['on'], g['ksp'], g['s0'], g['u'], g['P'], g['L3'], g['th'], g['nst'], g['L5'], g['L6'], G[8], g['cap'], g['smode'], g['elig']]
        key = np.array([Q.rng32(seed, s, 0, 9_400_000 + i) for i in range(2 * Q.KMAX)], np.int64)
        for i in np.argsort(key, kind='mergesort')[:int(GRID['START'] * 2 * Q.KMAX)]:
            j, k = divmod(int(i), Q.KMAX); ts[0, j, k] = 1; ts[1, j, k] = gr[2]; w[j, k] = G[8]
    return role, Wc, [w, U, E, sc, ts, tsc], gr
def stat(st): ts = st[4]; lv = int(ts[0].sum()); return [lv, int((ts[0] * ts[2]).sum()), lv * 8, int(ts[1].max()), int(ts[3].max())]
def w1(args):
    s, a, seed = args; G, TH, PH, LUT = genome(1.0); N = GRID['N']; cue, bg = Q.Q32(GRID['cue']), Q.Q32(GRID['bg'])
    role, Wc, st, gr = setup(s, seed, a, G); pres0 = s % 2; tf = np.array([32, 0, 0, 0], np.int64)
    out = np.zeros(18, np.int64); dwo = np.zeros((2, 5), np.int64); gc = np.zeros(3, np.int64); P = {}; curve = []
    def ep(st, cue_, cons, dly, pres):
        w, U, E, sc, ts, tsc = st; ctx = Q.rng32(seed, s, sc[9] + 1, 8_000_000) % 2; kcp = np.zeros(Q.KMAX, np.int64)
        Q.episode(s, seed, G, TH, PH, LUT, N, cue_, bg, role, Wc, w, U, E, sc, ctx, pres, cons, 0, 0, 0, kcp, out, GRID['Tn'], 15, 31, 0, dwo, 0, 1, 0, 1, 1, 0, gc,
                  X_RG, np.zeros(3, np.int64), dly, np.zeros(4, np.int64), np.zeros(3, np.int64), np.zeros((3, 2, Q.KMAX), np.int64), tf,
                  np.zeros((2, Q.KMAX), np.int64), np.zeros((2, Q.KMAX), np.int64), np.zeros((2, Q.KMAX), np.int64), gr, ts, tsc)
    def probe(st, tag, d, pres):
        w, U, E, sc, ts, tsc = st; res = np.zeros(4, np.int64)
        Q.probe(s, seed, G, TH, PH, LUT, N, cue, bg, role, Wc, w, U, E, sc, pres, 1, 50_000_000 + d * 10_000, GRID['rep'], res, X_RG, tf, gr, ts)
        P[tag] = (int(res[0]) + int(res[1])) / 20 - .5; P[f'{tag}_live'] = stat(st)
    for t in range(GRID['NTRAIN']):
        ep(st, cue, -1, 0, pres0)
        if t % 50 == 49: curve.append(stat(st))
    probe(st, 'D0', 0, pres0); snap = [x.copy() for x in st]; tsc0 = [int(x) for x in st[5]]
    for p in GRID['PS']:
        st2 = [x.copy() for x in snap]
        for e in range(GRID['DN']):
            ep(st2, 0, 1 if Q.rng32(seed, s, 60_000 + e, 8_100_000) < int(p * (1 << 32)) else 0, 0, pres0)
        probe(st2, f'noisy{p}', 3000 + int(p * 100), pres0)
    st2 = [x.copy() for x in snap]; fl = []
    for t in range(GRID['NFLIP']):
        ep(st2, cue, -1, 0, 1 - pres0)
        if t % 50 == 49: fl.append(stat(st2))
    probe(st2, 'flip', 7000, 1 - pres0)
    for d in range(1, max(GRID['DQ']) + 1):
        ep(st, 0, -1, 1, pres0)
        if d in GRID['DQ']: probe(st, f'D{d}', d, pres0)
    return dict(s=s, arm=a, P=P, curve=curve, flipcurve=fl, tsc_train=tsc0, tsc_end=[int(x) for x in st[5]])
def w2(args):
    s, a, seed = args; G, TH, PH, LUT = genome(1.0); N = GRID['N']; cue, bg = Q.Q32(GRID['cue']), Q.Q32(GRID['bg'])
    role, Wc, st, gr = setup(s, seed, a, G); tf = np.array([32, 0, 0, 0, 0, 0, 0, 0, 0], np.int64)
    out = np.zeros(18, np.int64); dwo = np.zeros((2, 5), np.int64); gc = np.zeros(3, np.int64); T = GRID['TMID']; inr = []; e1 = 0; lo, hi = GRID['TMIN'], GRID['TMAX']
    def ep(ctx, cue_, cons, po, dly):
        w, U, E, sc, ts, tsc = st; kcp = np.zeros(Q.KMAX, np.int64)
        Q.episode(s, seed, G, TH, PH, LUT, N, cue_, bg, role, Wc, w, U, E, sc, ctx, po, cons, 0, 0, 0, kcp, out, GRID['Tn'], 15, 31, 0, dwo, 0, 1, 0, 1, 1, 0, gc,
                  X_RG, np.zeros(3, np.int64), dly, np.zeros(4, np.int64), np.zeros(3, np.int64), np.zeros((3, 2, Q.KMAX), np.int64), tf,
                  np.zeros((2, Q.KMAX), np.int64), np.zeros((2, Q.KMAX), np.int64), np.zeros((2, Q.KMAX), np.int64), gr, ts, tsc)
    def score(d):
        w, U, E, sc, ts, tsc = st; res = np.zeros(4, np.int64)
        Q.probe(s, seed, G, TH, PH, LUT, N, cue, bg, role, Wc, w, U, E, sc, 1, 1, 50_000_000 + d * 10_000, GRID['rep'], res, X_RG, tf, gr, ts)
        return (int(res[1]) + GRID['rep'] - int(res[0])) / (2 * GRID['rep']) - .5
    for t in range(GRID['NTRAIN']):
        L = 4 + Q.rng32(seed, s, t, 9_100_000) % 3; ctx = 1 if T > GRID['TMID'] else 0
        ok = [lo <= T + L - c <= hi for c in GRID['COOL']]
        if ok[0] and ok[1]: cons, po = 0, 0
        elif not ok[0] and not ok[1]: cons, po = 1, 0
        else: cons, po = -1, (0 if ok[0] else 1)
        ep(ctx, cue, cons, po, 0); a_ = int(out[0]); T = T + L - GRID['COOL'][a_]; e1 += int(out[1]) == 1
        if T < lo - 20 or T > hi + 20: T = GRID['TMID']
        if t >= GRID['NTRAIN'] - 200: inr.append(lo <= T <= hi)
    d0 = score(0)
    for d in range(GRID['IDLE']): ep(0, 0, -1, 0, 1)
    return dict(s=s, arm=a, inrange=float(np.mean(inr)), e1=e1, D0=d0, D1000=score(GRID['IDLE']), live=stat(st))
def job(x): GRID.update(x[4]); return (w1 if x[0] == 1 else w2)(x[1:4])   # GRID passed explicitly (spawn-safe)
if __name__ == '__main__':
    mode = sys.argv[1]; NP = int(os.environ.get('NPROC', 4)); S = int(os.environ.get('S', GRID['S'])); seed = int(os.environ.get('SEED', GRID['seed']))
    if mode == 'smoke': S = 1; GRID.update(NTRAIN=100, DQ=(50, 100), DN=100, NFLIP=100, IDLE=100, rep=2); seed = 999_000_000
    print('setup sha256', hashlib.sha256(open(__file__, 'rb').read() + open(os.path.join(HERE, 'tis_body.py'), 'rb').read()).hexdigest(), flush=True)
    with Pool(NP) as pool: RR = pool.map(job, [(wd, s, a, seed, dict(GRID)) for a in ARMS for wd in (1, 2) for s in range(S)], chunksize=1)
    R1 = {a: [r for r in RR if r['arm'] == a and 'P' in r] for a in ARMS}; R2 = {a: [r for r in RR if r['arm'] == a and 'inrange' in r] for a in ARMS}
    json.dump(dict(W1=R1, W2=R2), open(os.path.join(HERE, f'growth_{mode}.json'), 'w'))
    m = lambda v: f'{np.mean(v):+.3f}±{np.std(v, ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0:.3f}'
    keys = ['D0', f'D{GRID["DQ"][0]}', f'D{GRID["DQ"][1]}'] + [f'noisy{p}' for p in GRID['PS']] + ['flip']
    print(f"{'arm':16s} " + ' '.join(f'{k:>13s}' for k in keys) + '  live/stable@D0   W2 in-range   W2 D1000')
    for a in ARMS:
        V = R1[a]; lv = np.mean([v['P']['D0_live'][0] for v in V]); sb = np.mean([v['P']['D0_live'][1] for v in V])
        print(f"{a:16s} " + ' '.join(f'{m([v["P"][k] for v in V]):>13s}' for k in keys) + f'  {lv:6.0f}/{sb:5.0f}   {np.mean([v["inrange"] for v in R2[a]]):.3f}   ' + m([v['D1000'] for v in R2[a]]), flush=True)
    if mode != 'smoke':
        f = lambda a, k: np.mean([v['P'][k] for v in R1[a]]); DK = f'D{GRID["DQ"][1]}'
        for nm in ('PRES', 'COIN'):
            a = f'GROW_{nm}'; c = [f(a, DK) >= .40 and f(a, 'noisy0.05') >= .40, f(a, 'flip') >= f('FIXED', 'flip') - .05,
                                   np.mean([v['inrange'] for v in R2[a]]) >= .90,
                                   (f(a, DK) - f(f'{nm}_noComp', DK) >= .10) or (f(a, 'flip') - f(f'{nm}_noComp', 'flip') >= .10)]
            print(a, 'criteria', c, 'PASS' if all(c) else 'FAIL', flush=True)
