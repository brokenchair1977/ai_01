# ELI v1 LIVE v1_003 = v1_002 + LIVING TISSUE laws (v2 frozen 2bb4bd1, COIN; env POOL: 24 finite | -1 unlimited). Memory = which synapses exist.
# v1_002: letter-keyed gates (kpg1), top-5 write cap, lock after 4 writes (lR4). Base: (chat 14, 12-11, Brian: "build ELI on Aster now"). One continuous life, bit-exact resumable.
# Body: v1_body tiles (586 cells each), KC input gate (kcm4), cell-gated readout (kro), HARD lock, bidirectional strong write,
# growth: Queen activates a fresh tile when the newest tile's free (unlocked) fraction < GROW; strong writes go to the newest tile.
# World: a stream of real English words through the frozen word organ (words.npz, 25 lines). New words keep arriving all life.
# The only teacher is physics: the wrong output erases the body's transient state (route (a) event). No score is read by the body.
# Everyday noise: every 4th episode is ordinary fast plasticity on an unrelated pattern.
# Usage: eli_v1_live.py <life_dir> [world_seed]   (KILL file in life_dir = save and stop)
import os, sys, json, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pure_body as body, cap_run as C, v1_body as T
LD = sys.argv[1]; WORLD = int(sys.argv[2]) if len(sys.argv) > 2 else 5000; os.makedirs(LD, exist_ok=True)
MX, GROW, KRO, SAVE_S, LOG_E = int(os.environ.get('MX', 64)), 0.30, 4, 60, int(os.environ.get('LOG_E', 2000)); MAXE = int(os.environ.get('MAXE', 0))
Z = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'words.npz')); PAT, LAB, W = Z['pat'], Z['lab'], Z['W']; NWD = len(LAB)
ORD = np.argsort([body.rng32(C.SEED, WORLD, i, 17_000_000) for i in range(NWD)], kind='mergesort')   # order words arrive in this life
G, TH, PH, LUT = body.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'genome.npz')); TH = TH.copy(); TH[7] = 0; G = G.copy(); G[11] = 6
NAMES = ['w2', 'U2', 'E2', 'sc2', 'osx', 'lock', 'tact', 'twr', 'ts', 'tsc']
SP = os.path.join(LD, 'state.npz')
r2, Wc2, w2, U2, E2, sc2, src, Wp, buf, scm, osx = T.birth(WORLD, C.SEED, G, 25, MX, 0, 0, 1, 0, 2)
lock = np.zeros((MX, 2, T.KMAX), np.int64); tact = np.array([1] + [0] * (MX - 1), np.int64); twr = tact.copy()
POOL = int(os.environ.get('POOL', 24))
START, UPK = float(os.environ.get('START', 1.0)), int(os.environ.get('UPK', 64))
SUPK = int(os.environ.get('SUPK', 0))   # Mac L7: stable-contact turnover period (0 = off, = v1_003)
gr = np.array([1, 6, 8, 1, POOL, 2, 32, 10, 1, 1, G[8], 64, UPK, SUPK], np.int64)
ts = np.zeros((4, MX, 2, T.KMAX), np.int64); tsc = np.zeros(8, np.int64)
for tl in range(MX):                                                 # birth: 5% of sites carry a live contact (counter rng)
    key = np.array([body.rng32(C.SEED, WORLD, tl, 9_400_000 + i) for i in range(2 * T.KMAX)], np.int64)
    for i in np.argsort(key, kind='mergesort')[:int(START * 2 * T.KMAX)]:
        j, k = divmod(int(i), T.KMAX); ts[0, tl, j, k] = 1; ts[1, tl, j, k] = gr[2]; w2[tl, j, k] = G[8]
e, cur, seen = 0, 0, np.zeros(NWD, np.int64)
if os.path.exists(SP):
    z = np.load(SP); [globals()[n].__setitem__(Ellipsis, z[n]) for n in NAMES]; e, cur = int(z['e']), int(z['cur']); seen[...] = z['seen']
def ep(ctx, pr, plast, short, tf):
    o = np.zeros(3, np.int64)
    T.episode(WORLD, C.SEED, G, TH, PH, LUT, 25, C.CUE, C.BG, r2, Wc2, w2, U2, E2, sc2, src, Wp, buf, scm, ctx, pr, plast, short, 0, MX, 0, 1, 0, 0,
              np.zeros(7, np.int64), o, tf, 4096, 0, lock, 3, 1, tact, twr, osx, 0, 0, 0, 0, PAT, 0, 0, 0, 15, 4, KRO, 0, 0, 1, 5, 4, gr, ts, tsc)
    return int(o[0])
def save():
    tmp = SP + '.tmp'
    with open(tmp, 'wb') as fh:
        np.savez(fh, e=e, cur=cur, seen=seen, **{n: globals()[n] for n in NAMES}); fh.flush(); os.fsync(fh.fileno())
    os.replace(tmp, SP)
def recall(items):   # frozen probe on a copy; the life itself is untouched
    k = [globals()[n].copy() for n in NAMES]; ok = 0
    for it in items:
        for n, v in zip(NAMES, k): globals()[n][...] = v
        sc2[9] = 900_000_000 + int(it); ok += ep(int(it), int(LAB[it]), 0, 1, 0) == LAB[it]
    for n, v in zip(NAMES, k): globals()[n][...] = v
    return ok / max(len(items), 1)
log = open(os.path.join(LD, 'life.jsonl'), 'a'); t0 = time.time(); tsv = t0; first_ok = first_n = run_ok = run_n = 0
while not os.path.exists(os.path.join(LD, 'KILL')) and not (MAXE and e >= MAXE):
    known = min(NWD, 32 + e // 300)                                   # vocabulary grows through life
    if e % 4 == 3:                                                    # everyday fast plasticity on an unrelated pattern
        ep(int(ORD[(e * 7919) % NWD]), 0, 1, 0, 0)
    else:
        i = int(ORD[int(body.rng32(C.SEED, WORLD, e, 18_000_000) % known)]); a = ep(i, int(LAB[i]), 0, 0, C.S); ok = int(a == LAB[i])
        if seen[i] == 0: first_ok += ok; first_n += 1
        seen[i] += 1; run_ok += ok; run_n += 1
    e += 1
    if cur < MX - 1 and e % 500 == 0 and (ts[0, cur] * ts[2, cur]).mean() > 0.5:   # tissue: new tile when half the newest tile's sites hold stable synapses
        cur += 1; tact[cur] = 1; twr[:] = 0; twr[cur] = 1
    if e % LOG_E == 0:
        rec = dict(e=e, known=known, tiles=cur + 1, acc=round(run_ok / max(run_n, 1), 3), first_sight=round(first_ok / max(first_n, 1), 3), first_n=first_n,
                   lockfrac_newest=round(float((lock[cur] >= 4).mean()), 3), live=int(ts[0].sum()), stable=int((ts[0] * ts[2]).sum()), sprouts=int(tsc[3]), prunes=int(tsc[4]), sec=round(time.time() - t0, 1))
        if e % (LOG_E * 10) == 0:
            old = ORD[:min(64, known)]; rec['recall_oldest64'] = round(recall(old), 3)
        log.write(json.dumps(rec) + '\n'); log.flush(); run_ok = run_n = 0
    if time.time() - tsv > SAVE_S: save(); tsv = time.time()
save(); log.write(json.dumps(dict(stopped=e)) + '\n')
