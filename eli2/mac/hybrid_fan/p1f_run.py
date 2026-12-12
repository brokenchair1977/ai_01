# Mac 12-11 HYBP1FAN (chat 14): p1_run + env FAN, CLAW uni|half (half = FAN/2 claws on current-word lines + rest on trace lines), DELTA 0|1.
# HYBRID P1 (chat 14, 12-11; Brian: "Yes, build P1" = LLM/text is a LIBRARY world ELI reads, never its body).
# World = real English: TinyStories (child-level stories), tokenised to the top V words (+ '.', <unk>); frozen MiniLM word organ ->
# random projection -> L lines, 10% on (data/ts_V*.npz). Body + law = c0's p1t2_run.run (P0 predict/surprise law in the tissue laws,
# env POOL/UPK/COIN/W0SPR), unchanged. Train: a contiguous NTR-token slice of the first 90% (per seed offset); test: 2000 tokens of the last 10%.
# Baselines: count tables order 1/2 on the SAME training slice. Control: bigram-resampled training stream (order destroyed above 1).
# usage: V=256 NTR=100000 S=16 ARMS=tissue,simple python p1_run.py
import sys, os, json, time, numpy as np
from collections import defaultdict, Counter
HERE = os.path.dirname(os.path.abspath(__file__))
import p1f_law as B

V, NTR, S, K = int(os.environ.get('V', 256)), int(os.environ.get('NTR', 100000)), int(os.environ.get('S', 16)), int(os.environ.get('K', 800))
FAN, CLAW, MODE = int(os.environ.get('FAN', 6)), os.environ.get('CLAW', 'uni'), 1 + 4 * int(os.environ.get('DELTA', 0)) + 8 * int(os.environ.get('WORDRO', 0)) + 2 * int(os.environ.get('BOTH', 0)) + 16 * int(os.environ.get('POOLS', 0)); TRC = 2 if int(os.environ.get('H2DL', 0)) else (3 if int(os.environ.get('TRN', 0)) else 1); NTE = 2000; TAG = os.environ.get('TAG', f'V{V}_N{NTR}')
z = np.load(os.path.join(HERE, '..', '..', 'aster', 'hybrid', 'data', f'ts_V{V}.npz')); SEQ = z['seq'].astype(np.int64); CODE = z['code'].astype(np.int64); L = CODE.shape[1]
cut = int(.9 * len(SEQ)); rng0 = np.random.default_rng(1_480_000)
TR, TE, TRs = [], [], []
for s in range(S):
    a = int(rng0.integers(0, cut - NTR)); b = int(rng0.integers(cut, len(SEQ) - NTE))
    TR.append(SEQ[a:a + NTR]); TE.append(SEQ[b:b + NTE])
TR, TE = np.array(TR), np.array(TE)
def table(tr, te, o):
    c = defaultdict(Counter); uni = Counter(tr.tolist())
    for t in range(o, len(tr)): c[tuple(tr[t - o:t])][tr[t]] += 1
    top = [v for v, _ in uni.most_common(5)]; r = []
    for t in range(2, len(te) - 1):
        ct = c.get(tuple(te[t + 1 - o:t + 1]))
        rk = [v for v, _ in ct.most_common(5)] if ct else []
        rk += [v for v in top if v not in rk]; r.append((rk[0] == te[t + 1], te[t + 1] in rk[:5]))
    return np.array(r)
t0 = time.time(); out = {}
known = (TE[:, 3:] != V - 1)          # score positions whose target word is in-vocabulary (t+1 for t>=2)
for o in (1, 2):
    R = np.array([table(TR[s], TE[s], o) for s in range(S)])
    out[f'table_o{o}'] = dict(top1=float(R[..., 0].mean()), top5=float(R[..., 1].mean()), top1_known=float(R[..., 0][known].mean()))
    print(TAG, 'table o', o, out[f'table_o{o}'], flush=True)
TRs = []
for s in range(S):                     # bigram-resampled control stream
    rg = np.random.default_rng(1_490_000 + s); M = np.full((V, V), 1e-9)
    np.add.at(M, (TR[s][:-1], TR[s][1:]), 1); M /= M.sum(1, keepdims=True); cm = M.cumsum(1)
    x = [int(TR[s][0])]; u = rg.random(NTR)
    for i in range(1, NTR): x.append(min(int(np.searchsorted(cm[x[-1]], u[i])), V - 1))
    TRs.append(x)
TRs = np.array(TRs, np.int64)
CODES = np.repeat(CODE[None], S, 0)
FI, FW, W0 = [], [], []
for s in range(S):
    rg = np.random.default_rng(1_495_000 + s)
    if os.environ.get('POOLS', '0') == '1': FI.append(np.array([rg.choice(L, FAN, replace=False) + (0 if k < K // 2 else L) for k in range(K)], np.int64))
    elif CLAW == 'half': FI.append(np.array([np.r_[rg.choice(L, FAN // 2, replace=False), L + rg.choice(L, FAN - FAN // 2, replace=False)] for _ in range(K)], np.int64))
    else: FI.append(np.array([rg.choice(2 * L, FAN, replace=False) for _ in range(K)], np.int64))
    FW.append(rg.integers(32768, 65537, (K, FAN)))
    W0.append(rg.integers(26214, 39322, (L, K)))
FI, FW, W0 = np.array(FI), np.array(FW), np.array(W0); nspr = max(1, round(6 * L * K / 1200))
for body in os.environ.get('ARMS', 'tissue,simple').split(','):
    for wn in ('true', 'shuf'):
        RES = np.zeros((S, NTE, 4), np.int64)
        B.batch(TR if wn == 'true' else TRs, TE, CODES, FI, FW, W0, MODE, TRC, 1 if body == 'tissue' else 0, nspr, RES)
        R1, R5 = RES[:, 3:NTE, 0], RES[:, 3:NTE, 1]
        d = dict(top1=float(R1.mean()), top5=float(R5.mean()), top1_known=float(R1[known[:, :R1.shape[1]]].mean()), sd_seed=float(R1.mean(1).std()),
                 live=float(RES[:, 0, 0].mean() / (L * K)), stable=float(RES[:, 0, 1].mean() / (L * K)), sprouts=float(RES[:, 0, 2].mean()), prunes=float(RES[:, 0, 3].mean()))
        out[f'{body}_{wn}'] = d; print(TAG, body, wn, json.dumps({k: round(v, 3) for k, v in d.items()}), f'{time.time() - t0:.0f}s', flush=True)
        json.dump(out, open(os.path.join(HERE, f'p1_result_{TAG}.json'), 'w'), indent=1)
print('DONE', f'{time.time() - t0:.0f}s')
