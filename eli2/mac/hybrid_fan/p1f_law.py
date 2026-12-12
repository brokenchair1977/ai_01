# Mac 12-11 HYBP1FAN: p1t2_run law + claw fan read from fi.shape[1] + mode bit 4 = graded delta rule (simple body only; tissue L3 skipped in delta).
# HYBRID P1t2 = p1t_run.py with POOL/UPK/COIN/W0SPR from env (diagnostic of the V128 tissue gap), cache off.
# HYBRID P1t (c0, 12-11; chat 14 GO): P0 predict/surprise law PORTED INTO the tissue laws (v1_003 + L7: COIN, POOL24, START1, UPK1024, SUPK256).
# Same body as p0_run.py (sparse kWTA layer -> L prediction lines), plus per contact (line,k): live/store/stable/returns.
#  Readout + writes see LIVE contacts only. Per step (= episode): L3 trophic return: each line that FIRED (predicted on) splits POOL among its live
#  contacts from active cells (remainder from a random start), store capped 64, returns++; COIN: an erase on that line (expected-absent) costs 2.
#  Every UPK steps: L2 upkeep (unstable store -1), L4 prune (store<=0 -> dead), L5 stabilise (returns >= 10), L1 sprout NSPR dead sites (x4 if L6
#  injury: >=3 erase-steps in last 10, lasts 20 steps), sprout w = G[8] = 1235, store 8. Every SUPK steps: L7 stable contacts pay 1, die at 0.
#  NSPR = round(6 * sites / 1200) (v1 tile has 1200 sites). Not ported: v1_002 lock (lR4), kcm/kro gates, race readout (P0 has 1 cell per line).
# Worlds: V16 = P0 grammar; V128 = 40 random sentences (len 4-7) over 128 words, hub words shared, 8 two-way branch slots, code128 (128 lines).
# Position classes from the true generator: det (bigram-determined), ord2 (determined only with 2-back), amb (irreducible).
import sys, os, json, time, numpy as np
from numba import njit, prange
HERE = os.path.dirname(os.path.abspath(__file__))
FAN, KW, ETA, W0SPR = 6, int(os.environ.get('KW', 20)), 4096, 1235
POOL, START, UPK, SUPK, CAP, STO0, NRET, COIN = int(os.environ.get('POOL',24)), 1.0, int(os.environ.get('UPK',1024)), 256, 64, 8, 10, int(os.environ.get('COIN',2))
W0SPR = int(os.environ.get('W0SPR', 1235))
POOLPC = int(os.environ.get('POOLPC', 0))
DSH = int(os.environ.get('DSH', 4))   # word-cell delta step = error >> DSH   # Mac: fixed return per eligible contact on a fired line (0 = split POOL)

def grammar(V):
    if V == 16: return [[[0], [1], [2], [3], [4], [5]], [[6], [7], [2], [8], [9], [10]], [[11], [12], [13], [14, 5], [15]]]
    r = np.random.default_rng(777); hubs = r.choice(128, 16, replace=False); S = []; order = r.permutation(128); oi = 0
    for i in range(40):
        s = []
        for j in range(int(r.integers(4, 8))):
            if r.random() < .3: s.append([int(r.choice(hubs))])
            else: s.append([int(order[oi % 128])]); oi += 1
        S.append(s)
    for b in range(8):
        i = int(r.integers(40)); j = int(r.integers(1, len(S[i]))); S[i][j] = [S[i][j][0], int(r.integers(128))]
    return S

def stream(rng, S, n, big=None, V=16):
    out = []
    if big is None:
        while len(out) < n:
            for slot in S[rng.integers(len(S))]: out.append(slot[rng.integers(len(slot))])
    else:
        out.append(0)
        while len(out) < n: out.append(rng.choice(V, p=big[out[-1]]))
    return np.array(out[:n], np.int64)

def counts(seq, order, V):
    from collections import defaultdict, Counter
    c = defaultdict(Counter)
    for t in range(order, len(seq)): c[tuple(seq[t - order:t])][seq[t]] += 1
    return c

@njit(cache=False)
def run(seqtr, seqte, code, fi, fw, w0, mode, trace, tis, nspr, sd, res):
    V, L = code.shape; K = fi.shape[0]; NI = 2 * L
    np.random.seed(sd)
    w = w0.copy(); x = np.zeros(NI, np.int64); u = np.zeros(K, np.int64); act = np.zeros(K, np.int64); tr = np.zeros(L, np.int64); MX = KW * 65536
    live = np.ones((L, K), np.int64); sto = np.full((L, K), STO0, np.int64); stb = np.zeros((L, K), np.int64); ret = np.zeros((L, K), np.int64)
    if tis and START < 1.0:
        for l in range(L):
            for k in range(K):
                if np.random.random() >= START: live[l, k] = 0
    hb = 0; inj = 0; ep = 0
    wv = np.zeros((V if mode & 8 else 1, K), np.int64)
    if mode & 8:
        for v in range(V):
            for k in range(K): wv[v, k] = 26214 + np.random.randint(13108)
    for ph in range(2):
        seq = seqtr if ph == 0 else seqte
        for t in range(seq.shape[0] - 1):
            wd = seq[t]
            for l in range(L):
                x[l] = 65536 * code[wd, l]
                if trace == 2: x[L + l] = 65536 * code[seq[t - 1], l] if t > 0 else 0   # delay-line H2: exact previous-word code
                elif trace == 3: x[L + l] = tr[l]; tr[l] = (tr[l] * 46341 >> 16) + (x[l] * 19195 >> 16)   # normalised history trace (x(1-decay)), past words only
                elif trace: tr[l] = (tr[l] * 46341 >> 16) + x[l]; x[L + l] = tr[l] - x[l]
                else: x[L + l] = 0
            for k in range(K):
                a = np.int64(0)
                for q in range(fi.shape[1]): a += fw[k, q] * x[fi[k, q]] >> 16
                u[k] = a
            if mode & 16:                                 # two pools (Mac 12-12): cells 0..K/2-1 see only current-word lines, rest only trace lines; kWTA KW/2 in each
                h = K // 2; o = np.empty(K, np.int64); o1 = np.argsort(-u[:h]); o2 = np.argsort(-u[h:]) + h
                for q in range(KW // 2): o[q] = o1[q]
                for q in range(KW - KW // 2): o[KW // 2 + q] = o2[q]
                for q in range(KW, K): o[q] = 0
            else: o = np.argsort(-u)
            for k in range(K): act[k] = 0
            for q in range(KW): act[o[q]] = 1
            nx = seq[t + 1]
            if mode & 8:                                  # word-cell readout: one output cell per word, same local predict/surprise law
                if ph == 0:
                    for v in range(V):
                        d = np.int64(0)
                        for q in range(KW): d += wv[v, o[q]]
                        pr = 1 if 2 * d > MX else 0; ob = 1 if v == nx else 0; sg = 0
                        if mode & 4:                      # graded delta on the word cell (local: own drive vs own word's arrival)
                            g = ((ob * MX - d) // KW) >> DSH
                            for q in range(KW): wv[v, o[q]] = min(max(wv[v, o[q]] + g, 0), 65536)
                            continue
                        if pr == 1 and ob == 0: sg = -1
                        elif pr == 0 and ob == 1 and (mode & 1): sg = 1
                        elif pr == 1 and ob == 1 and (mode & 2): sg = 1
                        if sg != 0:
                            for q in range(KW): wv[v, o[q]] = min(max(wv[v, o[q]] + sg * ETA, 0), 65536)
                else:
                    dv = np.zeros(V, np.int64)
                    for v in range(V):
                        for q in range(KW): dv[v] += wv[v, o[q]]
                    r = 0
                    for v in range(V):
                        if v != nx and dv[v] >= dv[nx]: r += 1
                    res[1 + t, 0] = 1 if r == 0 else 0; res[1 + t, 1] = 1 if r < 5 else 0
                continue
            if ph == 0:
                anyer = 0
                for l in range(L):
                    d = np.int64(0)
                    for k in range(K):
                        if act[k] and live[l, k]: d += w[l, k]
                    pr = 1 if 2 * d > MX else 0; ob = code[nx, l]; sgn = 0
                    if mode & 4:                              # graded delta (Mac 12-11): same local compare, graded: dw = ETA*(observed - drive/MX)
                        g = ((ob * MX - d) // KW) >> 4
                        for k in range(K):
                            if act[k] and live[l, k]: w[l, k] = min(max(w[l, k] + g, 0), 65536)
                        continue
                    if pr == 1 and ob == 0: sgn = -1; anyer = 1
                    elif pr == 0 and ob == 1 and (mode & 1): sgn = 1
                    elif pr == 1 and ob == 1 and (mode & 2): sgn = 1
                    if sgn != 0:
                        for k in range(K):
                            if act[k] and live[l, k]: w[l, k] = min(max(w[l, k] + sgn * ETA, 0), 65536)
                    if tis and pr == 1:                       # L3 trophic return onto a line that fired, COIN cost on erase
                        nel = 0
                        for k in range(K):
                            if act[k] and live[l, k]: nel += 1
                        if nel > 0:
                            q_ = POOL // nel if POOLPC == 0 else POOLPC; r_ = POOL % nel if POOLPC == 0 else 0; o0 = np.random.randint(K)
                            for kq in range(K):
                                k = (kq + o0) % K
                                if act[k] and live[l, k]:
                                    g = q_ + (1 if r_ > 0 else 0)
                                    if r_ > 0: r_ -= 1
                                    sto[l, k] = min(sto[l, k] + g, CAP)
                                    if g > 0: ret[l, k] += 1
                                    if sgn == -1: sto[l, k] = max(sto[l, k] - COIN, 0)
                if tis:
                    ep += 1; hb = ((hb << 1) | anyer) & 1023
                    pc = 0
                    for b in range(10): pc += (hb >> b) & 1
                    if anyer and pc >= 3: inj = 20
                    if ep % SUPK == 0:
                        for l in range(L):
                            for k in range(K):
                                if live[l, k] and stb[l, k]:
                                    sto[l, k] -= 1
                                    if sto[l, k] <= 0: live[l, k] = 0; sto[l, k] = 0; stb[l, k] = 0; ret[l, k] = 0; res[0, 3] += 1
                    if ep % UPK == 0:
                        for l in range(L):
                            for k in range(K):
                                if live[l, k] and stb[l, k] == 0:
                                    sto[l, k] -= 1
                                    if sto[l, k] <= 0: live[l, k] = 0; sto[l, k] = 0; ret[l, k] = 0; res[0, 3] += 1
                                    elif ret[l, k] >= NRET: stb[l, k] = 1
                        for qq in range(nspr * (4 if inj > 0 else 1)):
                            for tt in range(4):
                                ix = np.random.randint(L * K); l = ix // K; k = ix % K
                                if live[l, k] == 0:
                                    live[l, k] = 1; sto[l, k] = STO0; stb[l, k] = 0; ret[l, k] = 0; w[l, k] = W0SPR; res[0, 2] += 1
                                    break
                    if inj > 0: inj -= 1
            else:
                lp = np.zeros(L)
                for l in range(L):
                    d = 0.0
                    for k in range(K):
                        if act[k] and live[l, k]: d += w[l, k]
                    lp[l] = min(max(d / MX, .02), .98)
                sc = np.zeros(V)
                for v in range(V):
                    s = 0.0
                    for l in range(L): s += np.log(lp[l]) if code[v, l] else np.log(1 - lp[l])
                    sc[v] = s
                r = 0
                for v in range(V):
                    if v != nx and sc[v] >= sc[nx]: r += 1
                res[1 + t, 0] = 1 if r == 0 else 0; res[1 + t, 1] = 1 if r < 5 else 0
    nl = 0; ns = 0
    for l in range(L):
        for k in range(K): nl += live[l, k]; ns += live[l, k] * stb[l, k]
    res[0, 0] = nl; res[0, 1] = ns

@njit(parallel=True, cache=False)
def batch(TR, TE, CODES, FI, FW, W0, mode, trace, tis, nspr, RES):
    for s in prange(TR.shape[0]): run(TR[s], TE[s], CODES[s], FI[s], FW[s], W0[s], mode, trace, tis, nspr, 5_000 + s, RES[s])

if __name__ == '__main__':
    S = int(os.environ.get('S', 64)); NTE = 2000; t0 = time.time(); out = {}
    org = np.load(os.path.join(HERE, 'organ_words.npz'))['pat']; c128 = np.load(os.path.join(HERE, 'code128.npy')).astype(np.int64)
    BENCH = [('V16', 16, 200, 3000), ('V16long', 16, 200, 30000), ('V128', 128, 400, 30000)]
    only = os.environ.get('ONLY');  BENCH = [b for b in BENCH if not only or b[0] in only.split(',')]
    for bn, V, K, NTR in BENCH:
        G = grammar(V); big = stream(np.random.default_rng(42), G, 200000)
        c1, c2 = counts(big, 1, V), counts(big, 2, V)
        def cls(a, b):
            if len(c1[(b,)]) <= 1: return 'det'
            if len(c2[(a, b)]) <= 1: return 'ord2'
            return 'amb'
        bigm = np.full((V, V), 1e-9)
        for (p,), cc in c1.items():
            for n_, m in cc.items(): bigm[p, n_] += m
        bigm /= bigm.sum(1, keepdims=True)
        TRt, TRs, TE, CODES, FI1, FW1, FI2, FW2, W0 = [], [], [], [], [], [], [], [], []
        for s in range(S):
            rng = np.random.default_rng(1_470_000 + s)
            TRt.append(stream(rng, G, NTR)); TE.append(stream(rng, G, NTE)); TRs.append(stream(rng, G, NTR, bigm, V))
            if V == 16:
                C = None
                while C is None or len({tuple(c) for c in C}) < V: C = org[rng.choice(org.shape[0], V, replace=False)]
                CODES.append(C)
            else: CODES.append(c128[rng.choice(c128.shape[0], V, replace=False)])
            L = CODES[-1].shape[1]
            for NI, a, b in ((L, FI1, FW1), (2 * L, FI2, FW2)):
                a.append(np.array([rng.choice(NI, FAN, replace=False) for _ in range(K)], np.int64)); b.append(rng.integers(32768, 65537, (K, FAN)))
            W0.append(rng.integers(26214, 39322, (L, K)))
        TRt, TRs, TE, CODES, W0 = map(np.array, (TRt, TRs, TE, CODES, W0)); FI1, FW1, FI2, FW2 = map(np.array, (FI1, FW1, FI2, FW2))
        L = CODES.shape[2]; nspr = max(1, round(6 * L * K / 1200))
        cl = np.array([['x'] + [cls(te[t - 1], te[t]) for t in range(1, NTE - 1)] for te in TE])
        for o in (1, 2):
            R = []
            for s in range(S):
                cc = counts(TRt[s], o, V); r = []
                for t in range(o, NTE):
                    ct = cc[tuple(TE[s][t - o:t])]; rk = sorted(range(V), key=lambda v: (-ct[v], v)); r.append((rk[0] == TE[s][t], TE[s][t] in rk[:5]))
                R.append(np.mean(r, 0))
            out[f'{bn}_table_o{o}'] = {'top1': float(np.mean(R, 0)[0]), 'top5': float(np.mean(R, 0)[1])}; print(bn, 'table o', o, out[f'{bn}_table_o{o}'], flush=True)
        arms = [('other_tr2', 1, 1)]
        for body in ('tissue',):
            for an, md, trc in arms:
                for wn in ('true',):
                    RES = np.zeros((S, NTE, 4), np.int64)
                    batch(TRt if wn == 'true' else TRs, TE, CODES, FI2 if trc else FI1, FW2 if trc else FW1, W0, md, trc, 1 if body == 'tissue' else 0, nspr, RES)
                    R1, R5 = RES[:, 2:NTE, 0], RES[:, 2:NTE, 1]; cm = cl[:, 1:]
                    d = {'top1': float(R1.mean()), 'top5': float(R5.mean()), 'sd_seed': float(R1.mean(1).std())}
                    for c in ('det', 'ord2', 'amb'): d['top1_' + c] = float(R1[cm == c].mean()) if (cm == c).any() else None
                    d['live'] = float(RES[:, 0, 0].mean() / (L * K)); d['stable'] = float(RES[:, 0, 1].mean() / (L * K)); d['sprouts'] = float(RES[:, 0, 2].mean()); d['prunes'] = float(RES[:, 0, 3].mean())
                    out[f'{bn}_{body}_{an}_{wn}'] = d
                    print(bn, body, an, wn, json.dumps({k: (round(v, 3) if v is not None else None) for k, v in d.items()}), f'{time.time() - t0:.0f}s', flush=True)
        out[f'{bn}_classfrac'] = {c: float((cl[:, 1:] == c).mean()) for c in ('det', 'ord2', 'amb')}; print(bn, 'classfrac', out[f'{bn}_classfrac'], flush=True)
        json.dump(out, open(os.path.join(HERE, 'p1t2_result_' + os.environ.get('TAG','x') + '.json'), 'w'), indent=1)
    print('DONE', f'{time.time() - t0:.0f}s')
