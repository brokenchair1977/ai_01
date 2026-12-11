# Route (a) port check: dcr_body (X=0, gmode 0, tf=[S,0,0,0]) must be bit-exact to Mac pure_body with tfS=S
# (same seeds, 2 worlds x 60 trials + probes), for plastic 1 and plastic 0 (fast layer off), S in {64, 128}.
import sys, os, hashlib, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', '..', 'mac', 'route_a'))
import dcr_body as D, pure_body as M
G, TH, PH, LUT = D.load(os.path.join(HERE, '..', '..', 'genome.npz')); TH = TH.copy(); TH[7] = 0
cue, bg, N = D.Q32(.3), D.Q32(.02), 25
def life(Q, s, S, pl, mine):
    seed = 78_100_051; role, Wc, w, U, E, sc = Q.birth(s, seed, G, N); h = hashlib.sha256(); gc = np.zeros(3, np.int64)
    out = np.zeros(18, np.int64); dwo = np.zeros((2, 5), np.int64); tl = np.zeros((2, 60), np.int64)
    for tr in range(60):
        if tr % 20 == 0:
            res = np.zeros(4, np.int64); Q.probe(s, seed, G, TH, PH, LUT, N, cue, bg, role, Wc, w, U, E, sc, s % 2, 1, 50_000_000 + tr * 1000_000, 3, res); h.update(res.tobytes())
        ctx = Q.rng32(seed, s, sc[9] + 1, 8_000_000) % 2; kcp = np.zeros(600, np.int64)
        a = (s, seed, G, TH, PH, LUT, N, cue, bg, role, Wc, w, U, E, sc, ctx, s % 2, -1, 0, pl, 0, kcp, out, 60, 15, 31, 0, dwo, 0, 1, 0, 1, 1, 0, gc)
        if mine: Q.episode(*a, np.zeros(2, np.int64), np.zeros(3, np.int64), 0, np.zeros(4, np.int64), np.zeros(3, np.int64), np.zeros((3, 2, 600), np.int64), np.array([S, 0, 0, 0], np.int64))
        else: Q.episode(*a, -1, 0, tl, S)
        h.update(out[:8].tobytes())
    h.update(w.tobytes()); return h.hexdigest()
bad = 0
for S in (64, 128):
    for pl in (1, 0):
        for s in range(2):
            a = life(M, s, S, pl, 0); b = life(D, s, S, pl, 1)
            print('S', S, 'plastic', pl, 'world', s, 'MATCH' if a == b else 'MISMATCH', a[:16]); bad += a != b
print('mismatches', bad)
