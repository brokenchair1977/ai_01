# STAY1 pre-registered analysis (frozen with the protocol before the full run). python stay1_analyse.py s1_full.json [kept]
# RULE (section 8): per seed, statistic = mean over living bodies of a coupling gene (gi, gk, gd), averaged over log rows in the last 20% of H.
# 'Rises in FLOW only' = paired FLOW - X > 0 in >= 7/8 seeds AND mean difference > 2 SE, for X = YOKED (primary) and X = COPYERR0.
# gi sign: FLOW gi > 0 in >= 7/8 seeds AND mean > 2 SE. NOWORLD and LATE are descriptive only. A null means 'not within ~G generations'.
# 'kept': 16 living genomes (slot order) per snapshot (25/50/75/100% H) scored on the FOOD1 holdout battery v1, SIGNAL interface
# (original E0 food), S = 256, learned = on - off (NEG + POS). Kept = FLOW at 100% H >= seed genomes' score - 2 SE; arms compared by the same rule.
import sys, os, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import stay1_arena as A
GENES = {'gi': A.I_GI, 'gd': A.I_GD, 'gk': A.I_GK}
def ms(x): x = np.asarray(x, float); return x.mean(), (x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan)
def late(r, q): G = np.array(r['GLOG'])[:, q]; n = len(G); return float(G[int(.8 * n):].mean())
def rule(d):
    m, se = ms(d); pos = int((np.asarray(d) > 0).sum()); ok = pos >= 7 and m > 2 * se
    return ok, f'{pos}/{len(d)} positive, mean {m:+.1f} ± {se:.1f} -> {"SUPPORTED" if ok else "not supported"}'
if __name__ == '__main__':
    D = json.load(open(sys.argv[1])); R = D['results']; seeds = D['grid']['seeds']
    by = {(r['seed'], r['arm']): r for r in R}
    print('== turnover (births, deaths, mean population, generations = births / mean population)')
    for arm in ('FLOW', 'YOKED', 'COPYERR0', 'NOWORLD', 'LATE'):
        rows = [by[(s, arm)] for s in seeds if (s, arm) in by]
        if not rows: continue
        pops = [np.array(r['LOG'])[:, 1].mean() for r in rows]; gens = [r['births'] / max(p, 1) for r, p in zip(rows, pops)]
        print(f'  {arm:9s} births {np.mean([r["births"] for r in rows]):9.0f}  deaths {np.mean([r["deaths"] for r in rows]):9.0f}  pop {np.mean(pops):5.1f}  generations {np.mean(gens):6.1f}')
    ys = [by[(s, 'YOKED')] for s in seeds]
    lost = [r['yoke_lost'] / max(r['yoke_lost'] + r['yoke_delivered'], 1) for r in ys]
    print(f'== income matching: YOKED lost share {np.mean(lost):.3f} (range {min(lost):.3f}-{max(lost):.3f}); delivered / source FLOW inflow',
          f"{np.mean([r['yoke_delivered'] / by[(r['yoke_source_seed'], 'FLOW')]['inflow_total'] for r in ys]):.3f}")
    print('== DECISION RULE (last 20% of H)')
    for g, q in GENES.items():
        F = np.array([late(by[(s, 'FLOW')], q) for s in seeds])
        for X in ('YOKED', 'COPYERR0'):
            print(f'  {g}: FLOW - {X:8s}', rule(F - np.array([late(by[(s, X)], q) for s in seeds]))[1])
        if g == 'gi': print('  gi sign in FLOW:', rule(F)[1])
        print(f'  {g} descriptive: FLOW median {np.median(F):+.0f} | NOWORLD {np.mean([late(by[(s, "NOWORLD")], q) for s in seeds]):+.0f} | LATE {np.mean([late(by[(s, "LATE")], q) for s in seeds]):+.0f}')
    print('== flip-position log (flips per gene, mean per seed; same process in every arm, so a FLOW-only rise against equal flips = selection)')
    for g, q in GENES.items():
        print(f'  {g}: ' + '  '.join(f'{a} {np.mean([np.array(by[(s, a)]["FL"])[q].sum() for s in seeds]):.1f}' for a in ('FLOW', 'YOKED', 'COPYERR0')))
    if len(sys.argv) > 2 and sys.argv[2] == 'kept':
        sys.path.insert(0, os.path.join(HERE, '..', 'food1')); sys.path.insert(0, os.path.join(HERE, '..', 'ai_01_push', 'eli2', 'food1'))
        import body_f as F, stay1_seed as S
        LUT = S.seeds(1, 1, 1)[1]
        def learned(gen):
            G, TH, PH = gen[:25].copy(), gen[A.I_TH:A.I_TH + 16].copy(), gen[A.I_PH:A.I_PH + 4].copy(); v = {}
            for plast in (1, 0):
                sc = []
                for i, c in enumerate(F.CONDS):
                    N, cue, gap, dec, bur, Tf = F.CONDS[c]
                    Rr, Y, EV, TO = F.run_worlds(256, 320_000_000 + 104729 * i, G, TH, PH, LUT, N, F.Q32(cue), F.Q32(.02), gap, dec, bur, 90, Tf, plast, np.zeros(3, np.int64), np.array([0, 0, 0], np.int64))
                    s_ = F.score(Rr, Y, 30); sc.append(s_[0] + s_[1])
                v[plast] = np.mean(sc)
            return v[1] - v[0]
        base = [learned(g) for g in S.seeds(1, 1, 1)[0]]; print(f'== LEARNING KEPT: seed genomes L {base[0]:+.3f}  E {base[1]:+.3f}  (mean {np.mean(base):+.3f})')
        K = {}
        for arm in ('FLOW', 'YOKED', 'COPYERR0'):
            for s in seeds:
                r = by[(s, arm)]; SG, SA = np.array(r['SNAPG']), np.array(r['SNAPA'])
                K[(s, arm)] = [np.mean([learned(SG[k, i]) for i in np.where(SA[k] == 1)[0][:16]]) if SA[k].any() else np.nan for k in range(SG.shape[0])]
            print(f'  {arm:9s} by snapshot (25/50/75/100% H): ' + '  '.join(f'{ms([K[(s, arm)][k] for s in seeds])[0]:+.3f}' for k in range(4)))
        Fk = np.array([K[(s, 'FLOW')][-1] for s in seeds]); m, se = ms(Fk)
        print(f'  KEPT (FLOW at 100% >= seed mean - 2 SE): {m:+.3f} ± {se:.3f} vs {np.mean(base):+.3f} -> {"KEPT" if m >= np.mean(base) - 2 * se else "NOT KEPT"}')
        for X in ('YOKED', 'COPYERR0'): print(f'  learned FLOW - {X}:', rule(Fk - np.array([K[(s, X)][-1] for s in seeds]))[1])
