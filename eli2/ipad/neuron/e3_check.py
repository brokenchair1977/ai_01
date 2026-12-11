# E3 small test: dense (tz=det=1) vs event form, same hash per world; then bigger. Also reports how much work the event form skips.
import sys, os, hashlib, time, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..')))
import eli2_body as B, eli2_neuron as NR, e3_event as E3
G, TH, PH, LUT = B.load(os.path.join(HERE, '..', '..', 'genome.npz'))
G = G.copy(); G[18], G[19], G[20] = 98304, 65208, 49152; TH = TH.copy(); TH[7] = 0
FL = int(sys.argv[4]) if len(sys.argv) > 4 else 0                       # N7 subtractive trace floor F (LSB); 0 = off
FH = int(sys.argv[5]) if len(sys.argv) > 5 else 0                       # N9 subtractive floor on h (LSB); 0 = off
X = np.array([32768, 0, 0, 65536, 0, 1, 1, 0, 0, 0, 1 if FL else 0, FL, 0, FH], np.int64)
H = lambda r, y, w: hashlib.sha256(r.tobytes() + y.tobytes() + w.tobytes()).hexdigest()
nworld = int(sys.argv[1]) if len(sys.argv) > 1 else 3; ntr = int(sys.argv[2]) if len(sys.argv) > 2 else 10; R = int(sys.argv[3]) if len(sys.argv) > 3 else 4096
bad = 0; stat_tot = np.zeros(4, np.int64); td = te = 0.0; ticks = 0
for ci, (name, (N, cue, gap, dec, bur, Tf)) in enumerate(B.CONDS.items()):
    for s in range(nworld):
        seed = 108_000_000 + 104729 * ci
        t = time.perf_counter(); r, y, _, tk, w = NR.world_life(s, seed, G, TH, PH, LUT, N, B.Q32(cue), B.Q32(.02), gap, dec, bur, ntr, Tf, 1, X); td += time.perf_counter() - t
        st = np.zeros(4, np.int64)
        t = time.perf_counter(); r2, y2, w2 = E3.EV.world_life_ev(s, seed, G, TH, PH, LUT, N, B.Q32(cue), B.Q32(.02), gap, dec, bur, ntr, Tf, X, R, st); te += time.perf_counter() - t
        stat_tot += st; ticks += (ntr * (50 if Tf else (20 + gap if gap else 15) + 20))
        if H(r, y, w) != H(r2, y2, w2): bad += 1; print('MISMATCH', name, s)
r, y, _, _, w = NR.world_life(1, 1, G, TH, PH, LUT, 25, B.Q32(.3), B.Q32(.02), 0, 0, 0, 10, 0, 1, X)
st = np.zeros(4, np.int64); r2, y2, w2 = E3.EV.world_life_ev(1, 1, G, TH, PH, LUT, 25, B.Q32(.3), B.Q32(.02), 0, 0, 0, 10, 0, X, R, st)
out = dict(worlds=nworld * 6, trials=ntr, R=R, floor=FL, hfloor=FH, mismatches=bad, hash_dense=H(r, y, w), hash_event=H(r2, y2, w2),
           awake_contact_fraction=round(stat_tot[2] / (ticks * 600), 4), fast_wakes=int(stat_tot[0]), replay_wakes=int(stat_tot[1]), epoch_syncs=int(stat_tot[3]),
           sec_dense=round(td, 2), sec_event=round(te, 2))
print(json.dumps(out))
