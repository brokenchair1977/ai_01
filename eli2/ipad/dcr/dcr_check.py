# Port check: dcr_body with X=0 and gmode in {0,2,3} must be bit-exact to Mac s0c_body (same seeds, 2 worlds x 60 trials + probes).
import sys, os, hashlib, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', '..', 'stay0c'))
import dcr_body as D, s0c_body as M
G, TH, PH, LUT = D.load(os.path.join(HERE, '..', '..', 'genome.npz')); TH = TH.copy(); TH[7] = 0
cue, bg, N = D.Q32(.3), D.Q32(.02), 25
def life(Q, s, gm, gq, extra):
    seed = 78_100_051; role, Wc, w, U, E, sc = Q.birth(s, seed, G, N); h = hashlib.sha256(); gc = np.zeros(3, np.int64)
    out = np.zeros(18, np.int64); dwo = np.zeros((2, 5), np.int64)
    for tr in range(60):
        if tr % 20 == 0:
            res = np.zeros(4, np.int64); Q.probe(s, seed, G, TH, PH, LUT, N, cue, bg, role, Wc, w, U, E, sc, s % 2, 1, 50_000_000 + tr * 1000_000, 3, res); h.update(res.tobytes())
        ctx = Q.rng32(seed, s, sc[9] + 1, 8_000_000) % 2; kcp = np.zeros(600, np.int64)
        Q.episode(s, seed, G, TH, PH, LUT, N, cue, bg, role, Wc, w, U, E, sc, ctx, s % 2, -1, 0, 1, 0, kcp, out, 60, 15, 31, 0, dwo, 0, 1, gm, 1, 1, gq, gc, *extra)
        h.update(out.tobytes())
    h.update(w.tobytes()); h.update(gc.tobytes()); return h.hexdigest()
bad = 0
for gm, gq in ((0, 0), (2, D.Q32(.45)), (3, 0)):
    for s in range(2):
        a = life(M, s, gm, gq, ()); b = life(D, s, gm, gq, (np.zeros(2, np.int64), np.zeros(3, np.int64)))
        print('gmode', gm, 'world', s, 'MATCH' if a == b else 'MISMATCH', a[:16]); bad += a != b
print('mismatches', bad)
