# iPad neuron bench N4: plateau FORM (not just strength). Grid fixed in advance (committed before any run).
# Module eli2_neuron.py = E0 body + X = [rst, gg, shift]; X = 0 reproduces the E0 hash 2f40f71c...c6bb5 exactly.
#   rst  (Q16): input-reset. When a unit's own claws deliver net excitatory input (u > 0), h -= rst*h before decay.
#   gg   (Q16): gate-not-push. A held unit amplifies its own positive input: v += (gg*h)*u. Push term gpl*thr*h can be set to 0.
#   shift (bits): plateau decay h -= h >> shift instead of ap*h (integer-native, no multiply). 8 bits ~ ap .9961.
# Base law B = N1 clean winner: gpl 1.5, ap .995, kih 1.5. Controls: E0 baseline, B, plateau OFF (gpl 0).
# Phase 1: S=256, seeds 100M. Phase 2: E0 baseline + B + top 3 by phase-1 score, S=1024, fresh seeds 101M; rows on / learning OFF / TH[7]=0.
# Score = mean over 6 holdout conditions of (NEG+POS)/2. A WIN must beat B on score AND keep every NEG discrimination row
# (cue10, decoy, cue10_dec) within .05 of the E0 baseline.
import sys, os, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ELI2 = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, ELI2); sys.path.insert(0, HERE)
import eli2_body as B, eli2_neuron as NR

Q16 = lambda v: int(round(v * 65536))
B_LAW = dict(gpl=1.5, ap=.995, kih=1.5)
POINTS = [('E0', dict(), (0, 0, 0)), ('B', B_LAW, (0, 0, 0)), ('OFF', dict(gpl=0.0), (0, 0, 0))]
for kih in (.75, 1.5):                                  # input-reset
    for rst in (.25, .5, 1.0):
        POINTS.append((f'R_rst{rst}_kih{kih}', dict(B_LAW, kih=kih), (rst, 0, 0)))
for gpl in (0.0, 1.5):                                  # gate (with and without the push)
    for gg in (1.0, 2.0, 4.0, 8.0):
        POINTS.append((f'G_gpl{gpl}_gg{gg}', dict(B_LAW, gpl=gpl), (0, gg, 0)))
for kih in (.75, 1.5):                                  # shift decay
    POINTS.append((f'S8_kih{kih}', dict(B_LAW, kih=kih), (0, 0, 8)))
for gg in (2.0, 4.0):                                   # gate + reset, pure gate (no push)
    POINTS.append((f'GR_gg{gg}_rst.5', dict(B_LAW, gpl=0.0), (.5, gg, 0)))


def genome(G0, law):
    G = G0.copy()
    for k, i in (('gpl', 18), ('ap', 19), ('kih', 20)):
        if k in law: G[i] = Q16(law[k])
    return G


def xvec(x):
    return np.array([Q16(x[0]), Q16(x[1]), int(x[2]), 0, 0, 0, 0, 0, 0, 0], np.int64)


def bench(G, TH, PH, LUT, X, S, seed0, plast=1):
    out = {}
    for i, (name, (N, cue, gap, dec, bur, Tf)) in enumerate(B.CONDS.items()):
        R, Y = NR.run_worlds(S, seed0 + 104729 * i, G, TH, PH, LUT, N, B.Q32(cue), B.Q32(.02), gap, dec, bur, 90, Tf, plast, X)
        out[name] = B.score(R, Y, 30)
    out['score'] = round(float(np.mean([(a + b) / 2 for a, b in out.values()])), 4)
    return out


if __name__ == '__main__':
    G0, TH0, PH, LUT = B.load(os.path.join(ELI2, 'genome.npz'))
    if sys.argv[1] == 'phase1':
        res = {}
        for name, law, x in POINTS:
            t = time.time(); res[name] = bench(genome(G0, law), TH0, PH, LUT, xvec(x), 256, 100_000_000)
            print(name, json.dumps(res[name]), round(time.time() - t, 1), flush=True)
            json.dump(res, open(os.path.join(HERE, 'n4_phase1.json'), 'w'), indent=0)
    else:
        res = json.load(open(os.path.join(HERE, 'n4_phase1.json')))
        P = {n: (l, x) for n, l, x in POINTS}
        top = [n for n in sorted(res, key=lambda n: -res[n]['score']) if n not in ('E0', 'B', 'OFF')][:3]
        TH7 = TH0.copy(); TH7[7] = 0; out = {}
        for n in ['E0', 'B'] + top:
            G, X = genome(G0, P[n][0]), xvec(P[n][1])
            out[n] = dict(on=bench(G, TH0, PH, LUT, X, 1024, 101_000_000), off=bench(G, TH0, PH, LUT, X, 1024, 101_000_000, 0),
                          th7_0=bench(G, TH7, PH, LUT, X, 1024, 101_000_000))
            print(n, json.dumps(out[n]), flush=True)
            json.dump(out, open(os.path.join(HERE, 'n4_phase2.json'), 'w'), indent=1)
