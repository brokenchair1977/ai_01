# THERMAL PLANT stage 3: ELIGIBILITY TRACE law (chat 14 approved 12-11; RUN ON MAC). elg carries across episodes,
# decaying with half-life H in {1, 2, 4} episodes, so an erase also credits the last few choices (fan inertia = delayed effect).
# Same plant, worlds and PASS rule as stage 2; fresh seeds 137M. Was stage 2: (chat 14 GO 12-11): fan INERTIA + RPM sense + a LOAD-CHANGE world. Simulated, integer, bit-exact. No real fans.
# Fan speed level r in 0..3 lags the PWM command: HIGH -> r+1 (max 3), LOW -> r-1 (min 0). Cooling = 2 + 2r' (2..8).
# Load: base drifts (+-1 w.p. .05, kept in [3,7]) and JUMPS (w.p. .01 to a fresh value in [2,8]); L = base + {-1,0,+1}.
# Senses: temperature (ctx 1 if T > 70: lines 8-15, else lines 0-7) and RPM (sense 2: r <= 1 -> lines 16-19, r >= 2 -> lines 20-23).
# Consequence = physics of ELI's own action: E1 iff T' leaves [60, 80] (the simulator evaluates both actions only to feed the kernel's
#   consequence interface: one safe -> contingent; both safe -> forced preserve; both out -> forced erase). No score/reward is read.
# Phases: TRAIN 1000 steps (load world A). TEST-NEW: 300 steps on a fresh load world B, learning FROZEN (no plasticity, route a off):
#   measures generalisation. IDLE 1000 (bg only), then TEST-NEW again on world C (frozen): generalisation after retention.
# Rows: ref_off | A32_off (temp + RPM) | A32_off_tempOnly (RPM sense off) | A32_act_H1000.
# PASS (pre-registered): a route (a) row with frozen in-range >= .90 on B AND on C (after idle). Ceiling: temp rule .99.
import sys, os, json, hashlib, numpy as np
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(HERE, '..', 'dcr'); sys.path.insert(0, D); sys.path.insert(0, os.path.join(HERE, '..', 'machine'))
import dcr_body as Q
from dcr_run import genome, X_RG
GRID = dict(seed=137_000_000, S=32, NTRAIN=1000, TEST=300, IDLE=1000, cue=.3, bg=.02, N=25, Tn=60, TMIN=60, TMAX=80, TMID=70)
TD = lambda H: int(round(65536 * 2 ** (-1 / H)))
ROWS = {'ref_off': (0, 0, 0, 0, 1, 0), 'A32_off_noTrace': (32, 0, 0, 0, 1, 0), 'A32_off_tr1': (32, 0, 0, 0, 1, TD(1)),
        'A32_off_tr2': (32, 0, 0, 0, 1, TD(2)), 'A32_off_tr4': (32, 0, 0, 0, 1, TD(4)), 'A32_off_tr2_tempOnly': (32, 0, 0, 0, 0, TD(2))}   # (+ trace decay)
ROWS['A32_off_tr8'] = (32, 0, 0, 0, 1, TD(8))                                   # Mac c0: H8 arm added on chat 14's order (frozen rows unchanged)


def life(args):
    s, row, seed = args
    tfS, fsm, fsp, fast, rs, td = ROWS[row]; gm, pl0 = (3, 1) if fast else (0, 0)
    G, TH, PH, LUT = genome(1.0); N = GRID['N']; cue, bg = Q.Q32(GRID['cue']), Q.Q32(GRID['bg'])
    role, Wc, w, U, E, sc = Q.birth(s, seed, G, N); wsl = w.copy(); lkb = np.zeros((2, Q.KMAX), np.int64)
    tf = np.array([tfS, 0, 0, 0, fsm, fsp, 0, 0, 0, 0, td], np.int64); elp = np.zeros((2, Q.KMAX), np.int64); gc = np.zeros(3, np.int64)
    out = np.zeros(18, np.int64); dwo = np.zeros((2, 5), np.int64); lo, hi = GRID['TMIN'], GRID['TMAX']
    R = {}

    def ep(ctx, cue_, cons, po, dly, pl):
        kcp = np.zeros(Q.KMAX, np.int64)
        Q.episode(s, seed, G, TH, PH, LUT, N, cue_, bg, role, Wc, w, U, E, sc, ctx, po, cons, 0, pl, 0, kcp, out, GRID['Tn'], 15, 31, 0, dwo, 0, 1, gm, 1, 1, 0, gc,
                  X_RG, np.zeros(3, np.int64), dly, np.zeros(4, np.int64), np.zeros(3, np.int64), np.zeros((3, 2, Q.KMAX), np.int64), tf, wsl, lkb, elp)

    def world(tag, salt, steps, learn):
        T, r, base, inr, e1 = GRID['TMID'], 1, 5, [], 0
        tf[0] = tfS if learn else 0
        for t in range(steps):
            u = Q.rng32(seed, s, t, salt)
            if u % 100 == 0: base = 2 + (u >> 8) % 7
            elif u % 20 == 1: base = min(7, max(3, base + (1 if (u >> 8) & 1 else -1)))
            L = base + (u >> 12) % 3 - 1; ctx = 1 if T > GRID['TMID'] else 0
            tf[9] = (1 if r <= 1 else 2) if rs else 0
            rn = (max(0, r - 1), min(3, r + 1)); ok = [lo <= T + L - (2 + 2 * rn[a]) <= hi for a in (0, 1)]
            if ok[0] and ok[1]: cons, po = 0, 0
            elif not ok[0] and not ok[1]: cons, po = 1, 0
            else: cons, po = -1, (0 if ok[0] else 1)
            ep(ctx, cue, cons, po, 0, pl0 if learn else 0)
            a = int(out[0]); r = rn[a]; T = T + L - (2 + 2 * r); e1 += int(out[1]) == 1
            inr.append(lo <= T <= hi)
            if T < lo - 20 or T > hi + 20: T = GRID['TMID']
        R[tag] = float(np.mean(inr[-200:] if learn else inr)); R[tag + '_E1'] = e1
    world('train', 9_200_000, GRID['NTRAIN'], 1)
    world('testB', 9_300_000, GRID['TEST'], 0)
    tf[9] = 0
    for d in range(GRID['IDLE']): ep(0, 0, -1, 0, 1, pl0)
    world('testC', 9_400_000, GRID['TEST'], 0)
    return dict(s=s, row=row, **R)


if __name__ == '__main__':
    from m1_layouts import host
    print('host', json.dumps(host()), flush=True)
    print('setup sha256', hashlib.sha256(open(__file__, 'rb').read() + open(os.path.join(D, 'dcr_body.py'), 'rb').read()).hexdigest(), flush=True)
    with Pool(int(os.environ.get('NPROC', 4))) as pool:
        R = {a: pool.map(life, [(s, a, GRID['seed']) for s in range(GRID['S'])]) for a in ROWS}
    json.dump(R, open(os.path.join(HERE, 'thermo3_result.json'), 'w'))
    f = lambda a, k: np.asarray([v[k] for v in R[a]], float); sem = lambda x: x.std(ddof=1) / np.sqrt(len(x))
    for a in R:
        ok = f(a, 'testB').mean() >= .90 and f(a, 'testC').mean() >= .90
        print(f"{a:17s} train in-range {f(a, 'train').mean():.3f} (E1 {f(a, 'train_E1').mean():5.1f}) | frozen new-load B {f(a, 'testB').mean():.3f}±{sem(f(a, 'testB')):.3f}"
              f" | after idle, new-load C {f(a, 'testC').mean():.3f}±{sem(f(a, 'testC')):.3f}" + ('' if a == 'ref_off' else ('  PASS' if ok else '  FAIL')), flush=True)
