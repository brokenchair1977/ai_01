# DCR v0 RUNG 2 on the iPad third body (chat 14 / Mac derivation, 12-11). Pre-registered (DCR2_IPAD_PREREG.md); grid frozen at commit.
# Why: DCR v0 (DCR_IPAD_RESULT.md) showed the activity gate stays OPEN in background-only delay (16.9k open ticks) and background
# plasticity erases recall; only learning-off in the delay keeps it. Two content-free gates that should CLOSE in background:
#  abs (gmode 5): open only if layer fraction > pool avg AND > c, c a genome constant = 1.5 x measured background-only delay layer
#    fraction (pilot: off arm, 8 worlds, seeds 122M, delay episodes only).
#  aff (gmode 6): open only if this tick's excitatory input drive > its own running average (sensory change). Decay gene = 61440
#    (tau 16 ticks ~ the 15-tick cue: onset opens, sustained input and flat background do not).
# Each gate has its own exact-count yoked twin (per world, per episode, train + delay, deficit carried, logged flush). Ceiling:
#  act_off_delay (activity gate in training, learning off in delay). Reference: activity. 256 fresh worlds, seeds 123M. Same world,
#  probes, metrics and body as DCR v0 (dcr_body.py, RG law, reward-free, copies only).
# Calibration (pilot seeds 122M, 8 worlds, open ticks only, no BIAS; DCR2_IPAD_PREREG.md): background layer fraction 1095/65536 -> c = 1643.
#  Added after chat 14 relayed the Mac calibration: cnt2 / cnt3 (gmode 7: >= 2 / 3 input spikes this tick), each with a yoked twin.
#  abs at c=1643 is the NEGATIVE control (calibration: delay opens MORE than training).
# CHECK (pre-registered, per gate): delay open ticks <= 10% of training open ticks AND D0 >= its yoked twin's D0 AND
#  retention ret1000 >= act_off_delay's ret1000 - .03.
import sys, os, json, hashlib, numpy as np
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'machine'))
import dcr_body as Q
from dcr_run import genome, X_RG
GRID = dict(seed=123_000_000, pilot_seed=122_000_000, S=256, NTRAIN=1000, DS=(0, 200, 1000), rep=10, cue=.3, bg=.02, N=25, Tn=60, aff_decay=61440)
ARMS = {'activity': (3, 0), 'act_off_delay': (3, 0), 'abs': (5, None), 'abs_yoked': (4, 0), 'aff': (6, GRID['aff_decay']), 'aff_yoked': (4, 0), 'cnt': (7, None), 'cnt2': (7, 2), 'cnt2_yoked': (4, 0), 'cnt3': (7, 3), 'cnt3_yoked': (4, 0), 'off': (0, 0)}


def life(args):
    s, arm, seed, ntrain, DS, budgets, gq = args
    G, TH, PH, LUT = genome(1.0); N = GRID['N']; cue, bg = Q.Q32(GRID['cue']), Q.Q32(GRID['bg'])
    gm = ARMS[arm][0]
    role, Wc, w, U, E, sc = Q.birth(s, seed, G, N); pres = s % 2
    out = np.zeros(18, np.int64); dwo = np.zeros((2, 5), np.int64); gc = np.zeros(3, np.int64); ybd = np.zeros(3, np.int64); gst = np.zeros(4, np.int64)
    counts = []; P = {}; total = ntrain + max(DS); flush = 0; st = dict(deficit=0, otr=0, odl=0, fr_dl=0, tk_dl=0)

    def probe(tag, d):
        res = np.zeros(4, np.int64)
        Q.probe(s, seed, G, TH, PH, LUT, N, cue, bg, role, Wc, w, U, E, sc, pres, 1, 50_000_000 + d * 10_000, GRID['rep'], res, X_RG)
        P[tag] = (int(res[0]) + int(res[1])) / 20 - .5

    def ep(t, budget):
        dl = t >= ntrain
        plast = 0 if (arm == 'off' or (arm == 'act_off_delay' and dl)) else 1
        if gm == 4: ybd[0] = budget + st['deficit']; ybd[1] //= 2; ybd[2] //= 2
        u0 = gc[2]; o0 = gc[0]; f0 = gst[1]; k0 = gst[2]; ctx = Q.rng32(seed, s, sc[9] + 1, 8_000_000) % 2; kcp = np.zeros(Q.KMAX, np.int64)
        Q.episode(s, seed, G, TH, PH, LUT, N, 0 if dl else cue, bg, role, Wc, w, U, E, sc, ctx, pres, -1, 0, plast, 0, kcp, out,
                  GRID['Tn'], 15, 31, 0, dwo, 0, 1, gm, 1, 1, gq, gc, X_RG, ybd, 1 if dl else 0, gst)
        if gm == 4: st['deficit'] = int(ybd[0])
        if dl: st['odl'] += int(gc[0] - o0); st['fr_dl'] += int(gst[1] - f0); st['tk_dl'] += int(gst[2] - k0)
        else: st['otr'] += int(gc[0] - o0)
        return int(gc[2] - u0)

    probe('birth', -1)
    for t in range(total + 1):
        d = t - ntrain
        if d in DS: probe(d, d)
        if t == total: break
        counts.append(ep(t, budgets[t] if gm == 4 else 0))
    while gm == 4 and st['deficit'] > 0 and flush < 200:
        ep(total + flush, 0); flush += 1
    if gm == 4 and flush: probe('flushed', max(DS) + flush)
    return dict(s=s, arm=arm, P=P, updates=int(gc[2]), counts=counts, residual=st['deficit'], flush=flush, open_train=st['otr'],
                open_delay=st['odl'], delay_layer_frac_q16=st['fr_dl'] / max(st['tk_dl'], 1))


if __name__ == '__main__':
    from m1_layouts import host
    mode = sys.argv[1]; NP = int(os.environ.get('NPROC', 4))
    with Pool(NP) as pool:
        if mode == 'pilot':                                      # measures ONLY the background layer rate (off arm); no BIAS looked at
            R = pool.map(life, [(s, 'off', GRID['pilot_seed'], GRID['NTRAIN'], (0, 1000), None, 0) for s in range(8)])
            fr = float(np.mean([r['delay_layer_frac_q16'] for r in R])); print(json.dumps(dict(delay_layer_frac_q16=fr, c_q16=int(round(1.5 * fr)))), flush=True)
            for g, gq in [('abs', int(round(1.5 * fr))), ('abs', 2621), ('abs', 6554), ('cnt', 1), ('cnt', 2), ('cnt', 3), ('aff', GRID['aff_decay'])]:
                R = pool.map(life, [(s, g, GRID['pilot_seed'], GRID['NTRAIN'], (0, 1000), None, gq) for s in range(8)])
                tr = np.mean([r['open_train'] for r in R]); dl = np.mean([r['open_delay'] for r in R])
                print(g, gq, 'open frac train', round(tr / 60000, 3), 'delay', round(dl / 60000, 3), 'delay fall', round(1 - dl / max(tr, 1), 3), flush=True)
            sys.exit()
        if mode == 'smoke':                                      # mechanics: yoked counts exact, open ticks; no BIAS printed
            c = int(sys.argv[2])
            for g, yk, gq in (('abs', 'abs_yoked', c), ('aff', 'aff_yoked', GRID['aff_decay'])):
                a = pool.map(life, [(s, g, 999_000_000, 60, (0, 20), None, gq) for s in range(2)])
                y = pool.map(life, [(s, yk, 999_000_000, 60, (0, 20), np.array(a[s]['counts'], np.int64), 0) for s in range(2)])
                for s in range(2): print(g, s, 'upd', a[s]['updates'], 'yoked', y[s]['updates'], 'resid', y[s]['residual'], 'flush', y[s]['flush'], 'open tr/dl', a[s]['open_train'], a[s]['open_delay'])
            sys.exit()
        c = int(sys.argv[2])
        print('host', json.dumps(host()), flush=True)
        print('setup sha256', hashlib.sha256(open(__file__, 'rb').read() + open(os.path.join(HERE, 'dcr_body.py'), 'rb').read()).hexdigest(), 'c_q16', c, flush=True)
        GQ = {'activity': 0, 'act_off_delay': 0, 'abs': c, 'aff': GRID['aff_decay'], 'cnt2': 2, 'cnt3': 3, 'off': 0}
        R = {}
        for a in GQ:
            R[a] = {r['s']: r for r in pool.map(life, [(s, a, GRID['seed'], GRID['NTRAIN'], GRID['DS'], None, GQ[a]) for s in range(GRID['S'])])}
        for g in ('abs', 'aff', 'cnt2', 'cnt3'):
            R[g + '_yoked'] = {r['s']: r for r in pool.map(life, [(s, g + '_yoked', GRID['seed'], GRID['NTRAIN'], GRID['DS'], np.array(R[g][s]['counts'], np.int64), 0) for s in range(GRID['S'])])}
        res = {a: [{k: v for k, v in r.items() if k != 'counts'} for r in R[a].values()] for a in R}
        json.dump(dict(grid=GRID, c_q16=c, results=res), open(os.path.join(HERE, 'dcr2_ipad_result.json'), 'w'))
        def ms(x): x = np.asarray(x, float); return f'{x.mean():+.3f}±{x.std(ddof=1) / np.sqrt(len(x)):.3f}'
        print(f"{'arm':14s} {'updates':>10s} {'open_tr':>8s} {'open_dl':>8s} {'BIRTH':>13s} {'D0':>13s} {'D200':>13s} {'D1000':>13s} {'ret1000':>13s} flushmax resid")
        for a in R:
            V = list(R[a].values()); b = {d: [v['P'][d] for v in V] for d in ['birth'] + list(GRID['DS'])}
            print(f"{a:14s} {np.mean([v['updates'] for v in V]):10.0f} {np.mean([v['open_train'] for v in V]):8.0f} {np.mean([v['open_delay'] for v in V]):8.0f} {ms(b['birth'])} {ms(b[0])} {ms(b[200])} {ms(b[1000])} "
                  f"{ms(np.subtract(b[1000], b[0]))} {max(v['flush'] for v in V)} {max(v['residual'] for v in V)}", flush=True)
            if a.endswith('yoked') and any(v['flush'] for v in V): print('  after flush:', ms([v['P'].get('flushed', v['P'][1000]) for v in V]), flush=True)
