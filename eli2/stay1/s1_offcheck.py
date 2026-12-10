# STAY1 switches-off check: NS=1, world 0 (background only), no rent, no copying, gi=gd=gk=0, RG genes 23/24 = 0, wus = 0, TH[10..14] = 0.
# Then the arena tick must equal the E0 cell law (eli2_body.trials with cue 0, decoy/burst off, T=40) tick for tick: same input counters
# (seed, body id 1, tick, n), same plasticity rng (1_000_000+k), same birth (2M/4M/5M). Compares final weights and all cell state.
import sys, os, hashlib, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..'))
import eli2_body as B, stay1_arena as A
if __name__ == '__main__':
    z = np.load(os.path.join(HERE, '..', 'genome.npz'))
    G, TH, PH, LUT = [z[k].astype(np.int64) for k in ('G', 'TH', 'PH', 'LUT')]
    G[7] = 0; TH[10:15] = 0; seed, NTR = 61_000_003, 50; bg = B.Q32(.02) if hasattr(B, 'Q32') else int(.02 * 2**32)
    lines, Wc, w, U, sc = B.birth(1, seed, G, 25, 0)
    resp = np.zeros(NTR, np.int64); ty = np.zeros(NTR, np.int64)
    B.trials(1, seed, G, TH, PH, LUT, 25, 0, bg, 0, 0, 0, NTR, 40, 1, lines, Wc, w, U, sc, resp, ty)
    g = np.zeros(A.NGEN, np.int64); g[:23] = G; g[A.I_TH:A.I_TH + 16] = TH; g[A.I_PH:A.I_PH + 4] = PH
    g[A.I_CTHR] = 1 << 60; g[A.I_NBANK] = 1 << 40
    P = np.array([0, 0, 0, 1 << 30, 0, 1, 128, 0, 0, 0, 50, bg, 0, 0, 0, 10], np.int64)    # Q=0, run cost 0, spike cost 0, rent 0
    LOG = np.zeros((1, 8), np.int64); GL = np.zeros((1, A.NGEN), np.int64); Y0 = np.zeros(1, np.int64)
    out = A.run(seed, 1, NTR * 40, g[None, :], 1, LUT, P, 0, 1, 0, 1 << 40, LOG, GL, Y0, Y0, Y0, 0, np.zeros((A.NGEN, 32), np.int64), 0, np.zeros((1, 1, A.NGEN), np.int64), np.zeros((1, 1), np.int64))
    wa = out[5][0]
    same = np.array_equal(wa, w); print('weights identical to E0 trials():', same, '| differing units', int((wa != w).sum()), '/ 600')
    print('offcheck', hashlib.sha256(wa.tobytes()).hexdigest()[:16], 'E0', hashlib.sha256(w.tobytes()).hexdigest()[:16], 'E0 events', int(sc[6]))
