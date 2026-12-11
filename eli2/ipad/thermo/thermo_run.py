# THERMAL PLANT stage 1 (chat 14 / Brian rule 8, 12-11): SIMULATED, integer physics, bit-exact. No real fans.
# Plant: T (deg C, integer). Each episode = one control step: heat from load L in {4,5,6} (counter rng), cooling from fan PWM:
#   output 0 = fan LOW (cool 2), output 1 = fan HIGH (cool 8).  T' = T + L - cool(action).  Safe range [60, 80].
# Sense: temperature as lines. ctx = 1 (hot lines 8-15) if T > 70, else ctx = 0 (cool lines 0-7), during t<15 (the DCR sense window).
#   RPM is NOT sensed in stage 1: the kernel has one sense window; the plant has no fan memory, so RPM adds nothing yet (note).
# Consequence = physics of ELI's OWN action: E1 (erase) iff T' leaves [60, 80]. The simulator evaluates T' for both actions only
#   to pass the consequence into the kernel's interface: if exactly one action stays safe -> contingent (pres_out = that action);
#   if both stay safe -> forced preserve; if both leave -> forced erase. No score/reward is read by the body.
# Rows: ref_off (no learning) | A32_off (route a, fast off: DCR5 winner) | A32_act_H1000 (adopted setting) | A32_act_PNN (perm lock).
# Measures: in-range fraction (last 200 of 1000 steps), E1 count; probe score D0 and after 1000 idle episodes (bg only):
#   score = mean correct (cool->LOW, hot->HIGH) over 10 reps x 2 ctx - .5  (range -.5..+.5).
# PASS (pre-registered): in-range >= .90 AND D1000 score >= +.40 for a route (a) row; ref_off reported for contrast.
import sys, os, json, hashlib, numpy as np
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(HERE, '..', 'dcr'); sys.path.insert(0, D); sys.path.insert(0, os.path.join(HERE, '..', 'machine'))
import dcr_body as Q
from dcr_run import genome, X_RG
GRID = dict(seed=135_000_000, S=32, NTRAIN=1000, IDLE=1000, rep=10, cue=.3, bg=.02, N=25, Tn=60, TMIN=60, TMAX=80, TMID=70, COOL=(2, 8))
ROWS = {'ref_off': (0, 0, 0, 0, 0), 'A32_off': (32, 0, 0, 0, 0), 'A32_act_H1000': (32, 1, int(round(65536 * 2 ** (-1 / 1000))), 0, 1),
        'A32_act_PNN': (32, 0, 0, -1, 1)}            # (tfS, fsm, fsp, pnn, fast on)


def life(args):
    s, row, seed = args
    tfS, fsm, fsp, pnn, fast = ROWS[row]; gm, pl = (3, 1) if fast else (0, 0)
    G, TH, PH, LUT = genome(1.0); N = GRID['N']; cue, bg = Q.Q32(GRID['cue']), Q.Q32(GRID['bg'])
    role, Wc, w, U, E, sc = Q.birth(s, seed, G, N); wsl = w.copy(); lkb = np.zeros((2, Q.KMAX), np.int64)
    tf = np.array([tfS, 0, 0, 0, fsm, fsp, 0, pnn, 0], np.int64); gc = np.zeros(3, np.int64)
    out = np.zeros(18, np.int64); dwo = np.zeros((2, 5), np.int64); T = GRID['TMID']; inr = []; e1 = 0; lo, hi = GRID['TMIN'], GRID['TMAX']

    def ep(ctx, cue_, cons, po, dly):
        kcp = np.zeros(Q.KMAX, np.int64)
        Q.episode(s, seed, G, TH, PH, LUT, N, cue_, bg, role, Wc, w, U, E, sc, ctx, po, cons, 0, pl, 0, kcp, out, GRID['Tn'], 15, 31, 0, dwo, 0, 1, gm, 1, 1, 0, gc,
                  X_RG, np.zeros(3, np.int64), dly, np.zeros(4, np.int64), np.zeros(3, np.int64), np.zeros((3, 2, Q.KMAX), np.int64), tf, wsl, lkb)

    def score(d):
        res = np.zeros(4, np.int64)
        Q.probe(s, seed, G, TH, PH, LUT, N, cue, bg, role, Wc, w, U, E, sc, 1, 1, 50_000_000 + d * 10_000, GRID['rep'], res, X_RG, tf)
        return (int(res[1]) + GRID['rep'] - int(res[0])) / (2 * GRID['rep']) - .5
    for t in range(GRID['NTRAIN']):
        L = 4 + Q.rng32(seed, s, t, 9_100_000) % 3; ctx = 1 if T > GRID['TMID'] else 0
        ok = [lo <= T + L - c <= hi for c in GRID['COOL']]
        if ok[0] and ok[1]: cons, po = 0, 0
        elif not ok[0] and not ok[1]: cons, po = 1, 0
        else: cons, po = -1, (0 if ok[0] else 1)
        ep(ctx, cue, cons, po, 0)
        a = int(out[0]); T = T + L - GRID['COOL'][a]; e1 += int(out[1]) == 1
        if T < lo - 20 or T > hi + 20: T = GRID['TMID']            # plant guard: a runaway is re-seated (logged via in-range)
        if t >= GRID['NTRAIN'] - 200: inr.append(lo <= T <= hi)
    d0 = score(0)
    for d in range(GRID['IDLE']): ep(0, 0, -1, 0, 1)               # idle: background only, no sense, no consequence
    return dict(s=s, row=row, inrange=float(np.mean(inr)), e1=e1, D0=d0, D1000=score(GRID['IDLE']))


if __name__ == '__main__':
    from m1_layouts import host
    print('host', json.dumps(host()), flush=True)
    print('setup sha256', hashlib.sha256(open(__file__, 'rb').read() + open(os.path.join(D, 'dcr_body.py'), 'rb').read()).hexdigest(), flush=True)
    with Pool(int(os.environ.get('NPROC', 4))) as pool:
        R = {a: pool.map(life, [(s, a, GRID['seed']) for s in range(GRID['S'])]) for a in ROWS}
    json.dump(R, open(os.path.join(HERE, 'thermo_result.json'), 'w'))
    f = lambda a, k: np.asarray([v[k] for v in R[a]], float)
    for a in R:
        ok = a != 'ref_off' and f(a, 'inrange').mean() >= .90 and f(a, 'D1000').mean() >= .40
        print(f"{a:15s} in-range {f(a, 'inrange').mean():.3f}  E1 {f(a, 'e1').mean():6.1f}  D0 {f(a, 'D0').mean():+.3f}±{f(a, 'D0').std(ddof=1) / np.sqrt(len(R[a])):.3f}"
              f"  D1000 {f(a, 'D1000').mean():+.3f}±{f(a, 'D1000').std(ddof=1) / np.sqrt(len(R[a])):.3f}" + ('' if a == 'ref_off' else ('  PASS' if ok else '  FAIL')), flush=True)
