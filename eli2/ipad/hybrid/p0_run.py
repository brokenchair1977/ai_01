# HYBRID P0 (c0, 12-11; chat 14 GO). Law test only: next-word PREDICT / per-line SURPRISE on 25 output lines.
# Body: 25 input lines (current word code) [+25 trace lines, H2] -> K=200 sparse cells (fan 6, kWTA 20) -> 25 prediction lines.
# Integer Q16. Prediction line l is ON iff drive_l > half of max (mean contact > .5). Local compare when the next word arrives:
#   expected-absent  -> depress active contacts (route a; all arms)
#   present-unexpected -> potentiate (a+ other)      confirmed-on -> potentiate (a+ pres)
# Decode (frozen test): per-line log-likelihood rank over the 16-word vocab, p_l = drive_l/max clamped [.02,.98].
# World: 16 words. Sentences A: 0 1 2 3 4 5 | B: 6 7 2 8 9 10 | C: 11 12 13 {14|5} 15 (branch .5), sentence pick uniform.
#   after word 2 the next word needs 2-back (order-2); after 13 is a true 50/50 branch; sentence starts are 3-way.
# Shuffle control: train on a stream sampled from the BIGRAM chain of the true world (order-2 destroyed), test on the true stream.
# Codes: 'org' = 16 random words of the 1200-word organ code (MiniLM->25 lines; collisions possible); 'rnd' = 16 random codes min Hamming>=8.
import sys, os, json, time, numpy as np
from numba import njit, prange
HERE = os.path.dirname(os.path.abspath(__file__))
V, L, K, FAN, KW, ETA = 16, 25, 200, 6, 20, 4096
SENT = [[0, 1, 2, 3, 4, 5], [6, 7, 2, 8, 9, 10], [11, 12, 13, -1, 15]]

def stream(rng, n, bigram=None):
    out = []
    if bigram is None:
        while len(out) < n:
            s = SENT[rng.integers(3)]
            for wd in s: out.append(wd if wd >= 0 else (14 if rng.integers(2) else 5))
    else:
        out.append(0)
        while len(out) < n: out.append(rng.choice(V, p=bigram[out[-1]]))
    return np.array(out[:n], np.int64)

def bigram_of(seq):
    c = np.ones((V, V)) * 1e-9
    for a, b in zip(seq[:-1], seq[1:]): c[a, b] += 1
    return c / c.sum(1, keepdims=True)

def rnd_codes(rng):
    while True:
        C = []
        for _ in range(2000):
            c = rng.integers(0, 2, L)
            if c.sum() < 6: continue
            if all((c != d).sum() >= 8 for d in C): C.append(c)
            if len(C) == V: return np.array(C, np.int64)

@njit(cache=True)
def run(seqtr, seqte, code, Wc, w0, mode, trace, res):
    # mode bit1 = other, bit2 = pres. res: [top1, top5] per test step (written as 0/1) for positions; returns via res[t,0..1]
    NI = Wc.shape[1]; w = w0.copy(); x = np.zeros(NI, np.int64); u = np.zeros(K, np.int64); act = np.zeros(K, np.int64)
    tr = np.zeros(L, np.int64); MX = KW * 65536
    for ph in range(2):
        seq = seqtr if ph == 0 else seqte
        for t in range(seq.shape[0] - 1):
            wd = seq[t]
            for l in range(L):
                x[l] = 65536 * code[wd, l]
                if trace: tr[l] = (tr[l] * 46341 >> 16) + x[l]; x[L + l] = tr[l] - x[l]   # H2: echo of past words
            for k in range(K):
                a = np.int64(0)
                for i in range(NI): a += Wc[k, i] * x[i] >> 16
                u[k] = a
            o = np.argsort(-u)
            for k in range(K): act[k] = 0
            for q in range(KW): act[o[q]] = 1
            nx = seq[t + 1]
            if ph == 0:
                for l in range(L):
                    d = np.int64(0)
                    for k in range(K):
                        if act[k]: d += w[l, k]
                    pr = 1 if 2 * d > MX else 0; ob = code[nx, l]
                    sgn = 0
                    if pr == 1 and ob == 0: sgn = -1
                    elif pr == 0 and ob == 1 and (mode & 1): sgn = 1
                    elif pr == 1 and ob == 1 and (mode & 2): sgn = 1
                    if sgn != 0:
                        for k in range(K):
                            if act[k]: w[l, k] = min(max(w[l, k] + sgn * ETA, 0), 65536)
            else:
                lp = np.zeros(L); 
                for l in range(L):
                    d = 0.0
                    for k in range(K):
                        if act[k]: d += w[l, k]
                    lp[l] = min(max(d / MX, .02), .98)
                sc = np.zeros(V)
                for v in range(V):
                    s = 0.0
                    for l in range(L): s += np.log(lp[l]) if code[v, l] else np.log(1 - lp[l])
                    sc[v] = s
                # rank of true word (ties count against)
                r = 0
                for v in range(V):
                    if v != nx and sc[v] >= sc[nx]: r += 1
                res[t, 0] = 1 if r == 0 else 0; res[t, 1] = 1 if r < 5 else 0

@njit(parallel=True, cache=True)
def batch(TR, TE, CODES, WCS, W0S, mode, trace, RES):
    for s in prange(TR.shape[0]): run(TR[s], TE[s], CODES[s], WCS[s], W0S[s], mode, trace, RES[s])

def table(tr, te, order):
    from collections import Counter, defaultdict
    c = defaultdict(Counter)
    for t in range(order, len(tr)): c[tuple(tr[t - order:t])][tr[t]] += 1
    r = []
    for t in range(order, len(te) - 0):
        if t >= len(te): break
        cc = c[tuple(te[t - order:t])]; rk = sorted(range(V), key=lambda v: -cc[v])
        r.append((rk[0] == te[t], te[t] in rk[:5]))
    return np.array(r, float)

if __name__ == '__main__':
    S = int(os.environ.get('S', 64)); NTR, NTE = int(os.environ.get('NTR', 3000)), 1000; t0 = time.time()
    org = np.load(os.path.join(HERE, 'organ_words.npz'))['pat']
    out = {'S': S, 'NTR': NTR, 'NTE': NTE}
    # position classes in test: next word follows 2 (order-2), follows 13 (branch), follows sentence end 5/10/15 (start), else deterministic
    def cls(prev): return 'ord2' if prev == 2 else 'branch' if prev == 13 else 'start' if prev in (5, 10, 15) else 'det'
    for codename in ['rnd', 'org']:
        for wname in ['true', 'shuf']:
            TR, TE, CODES, WCS1, WCS2, W0S = [], [], [], [], [], []
            for s in range(S):
                rng = np.random.default_rng(1_460_000 + s)
                tr = stream(rng, NTR); te = stream(rng, NTE)
                if wname == 'shuf': tr = stream(rng, NTR, bigram_of(stream(rng, 20000)))
                TR.append(tr); TE.append(te)
                if codename == 'rnd': CODES.append(rnd_codes(rng))
                else: CODES.append(org[rng.choice(org.shape[0], V, replace=False)])
                for NI, lst in ((L, WCS1), (2 * L, WCS2)):
                    Wc = np.zeros((K, NI), np.int64)
                    for k in range(K): Wc[k, rng.choice(NI, FAN, replace=False)] = rng.integers(32768, 65537, FAN)
                    lst.append(Wc)
                W0S.append(rng.integers(26214, 39322, (L, K)))
            TR, TE, CODES, W0S = map(np.array, (TR, TE, CODES, W0S))
            if codename == 'org':
                hd = [min(((c[i] != c[j]).sum() for j in range(V) if j != i)) for c in CODES for i in range(V)]
                out['org_code_minHam_mean'] = float(np.mean(hd)); out['org_code_dup_frac'] = float(np.mean(np.array(hd) == 0))
            cl = np.array([[cls(p) for p in te[:-1]] for te in TE])
            arms = [('dep', 0, 0), ('other', 1, 0), ('pres', 2, 0), ('both', 3, 0), ('both_tr2', 3, 1), ('other_tr2', 1, 1)]
            for an, md, trc in arms:
                RES = np.zeros((S, NTE - 1, 2), np.int64)
                batch(TR, TE, CODES, np.array(WCS2 if trc else WCS1), W0S, md, trc, RES)
                d = {'top1': float(RES[..., 0].mean()), 'top5': float(RES[..., 1].mean()), 'top1_sd_seed': float(RES[..., 0].mean(1).std())}
                for c in ('det', 'ord2', 'branch', 'start'): d['top1_' + c] = float(RES[..., 0][cl == c].mean())
                out[f'{codename}_{wname}_{an}'] = d
                print(codename, wname, an, json.dumps({k: round(v, 3) for k, v in d.items()}), f'{time.time() - t0:.0f}s', flush=True)
    for order in (1, 2):
        R = np.array([table(stream(np.random.default_rng(1_460_000 + s), NTR), stream(np.random.default_rng(9_460_000 + s), NTE), order).mean(0) for s in range(S)])
        out[f'table_order{order}'] = {'top1': float(R[:, 0].mean()), 'top5': float(R[:, 1].mean())}
        print('table order', order, out[f'table_order{order}'], flush=True)
    # ideal: det 1, ord2 1, branch .5, start 1/3; mix by class frequency in true stream
    json.dump(out, open(os.path.join(HERE, 'p0_result.json'), 'w'), indent=1); print('DONE', f'{time.time() - t0:.0f}s')
