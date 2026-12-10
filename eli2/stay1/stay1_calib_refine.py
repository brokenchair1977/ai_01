# STAY1 calibration v0.5 REFINE (inside the viable range found by v0.5: primary t0-9, 3:1, gamma 1.0-1.4) (flow window W: 'cue' t0-9 vs 'late' t15-24; v0.4 seeds fired ~95% of output in t0-9 and could not reach t15-24) (VIABILITY ONLY), calibration seed 900_001 (disjoint from test seeds). Nothing but viability is looked at.
# v0.4: rent C_MEM = run cost (v0.3: dormant bodies paid only rent, the grant covered it, nobody died). Grant Q = gamma*NS*RUN*g/(e+g),
#   gamma < 1: a full arena cannot pay everyone's rent -> starvation is possible. Per-body budget at a half arena Bh = 2*gamma*RUN/(g/(e+g))...
#   flow cap per trial FCAP = 2*TT*Bh*e/(e+g) with Bh = 2*gamma*RUN (a body acting on every fed window earns Bh*e/(e+g) per tick).
# Arms: world 1 FLOW (earned by own spikes), 2 PASSIVE (same flow on coin flips), 0 NOWORLD (grant only).
# Viable = second half: population within [25%, 95%] of NS, births > 0 and deaths > 0, alive at the end.
import sys, json, time, numpy as np
import stay1_arena as A, stay1_seed as S
NS, SWEEPS = 64, int(sys.argv[1]) if len(sys.argv) > 1 else 100_000
if __name__ == '__main__':
    out = []
    K = 586; RUN = (1000 * K) // 600; MEM = RUN; size = 4 * A.NGEN + K * 128
    for (W0, W1) in ((0, 10),):
     for e, g in ((3, 1),):
        for alpha in (1.0, 1.1, 1.3, 1.4):                     # alpha = gamma (Q < NS*rent holds for all: g/(e+g)*gamma < 1)
            Bh = 2 * alpha * RUN; Q = int(alpha * NS * RUN * g / (e + g)); FCAP = int(2 * A.TT * Bh * e / (e + g)); FLOW = max(FCAP // 4, 1)
            cb = max(1, int(2000 * RUN) // size)                 # a copy costs 2000 run-ticks
            GEN0, LUT = S.seeds(cthr=size * cb + 200_000, cfrac=32768, nbank=200_000)
            Y0 = np.zeros(1, np.int64)
            for world in (1, 2):
                P = np.array([Q, 1000, 50, 200, 200, cb, 128, int(.01 * 2**32), FLOW, FCAP, 50, int(.02 * 2**32), int(.3 * 2**32), MEM, W0, W1], np.int64)
                LOG = np.zeros((SWEEPS // 1000, 8), np.int64); GL = np.zeros((SWEEPS // 1000, A.NGEN), np.int64)
                t = time.time(); A.run(900_001, NS, SWEEPS, GEN0, 16, LUT, P, world, 1, 0, 1000, LOG, GL, Y0, Y0, Y0, 0, np.zeros((A.NGEN, 32), np.int64), 0, np.zeros((1, 1, A.NGEN), np.int64), np.zeros((1, 1), np.int64))
                h = LOG[len(LOG) // 2:]
                pop = (int(h[:, 1].min()), int(h[:, 1].max())); db = int(h[-1, 2] - h[0, 2]); dd = int(h[-1, 3] - h[0, 3])
                ok = bool(LOG[-1, 1] > 0 and pop[0] >= .25 * NS and pop[1] <= .95 * NS and db > 0 and dd > 0)
                r = dict(win=f'{W0}-{W1}', split=f'{e}:{g}', alpha=alpha, cost_byte=cb, world=world, pop2=pop, births2=db, deaths2=dd, final=int(LOG[-1, 1]),
                         inflow_last=int(LOG[-1, 5]), viable=ok, sec=round(time.time() - t))
                out.append(r); print(r, flush=True)
    json.dump(out, open('stay1_calib_refine.json', 'w'), indent=1)
