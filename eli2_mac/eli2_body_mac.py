# ELI2 E0, Mac (ARM) port of eli2_kernel_spec.md v0.2. Integer-only body: every state i64-held Q16 (1.0 = 65536), fixed tick order,
# rng = splitmix64(seed ^ tile<<48 ^ tick<<20 ^ i) top 32 bits. Reference body: R2_wide law + layer + plateau (no organ, no push).
# Params: built here from ref_genome.npy (float64 decode -> Q16 round) until Aster's genome.eli2 arrives; params_mac.json is written so
# the two builds can be diffed number by number.
# Usage:
#   python eli2_body.py hash                -> sha256 of full state after each of 10 trials, world seed 1, s=0, base (N=20, cue .3)
#   python eli2_body.py holdout [S] [ntr]   -> holdout v1 conditions, NEG/POS (+ plasticity off), json
#   python eli2_body.py speed               -> ticks/s, events/s, ns per byte
import sys, json, time, hashlib, numpy as np, numba as nb

Q = 65536
KMAX, TILE = 600, 10
TERMS = ['xbar*s', 'x*ybar', 'xbar*ybar', 'x', 'xbar', 's', 'ybar', 'w', 'xbar*c', 'xbar*c*c', 'm*e', 'm*xbar', 'm*ybar', 'm', 'm*w', 'e']
LAYER = [('K', 40, 560), ('fan', 1, 15), ('finh', 0, 12), ('thr', .1, 7.9), ('lgapl', -1, 3), ('ginh', .2, 3.8), ('akc', 0, .98), ('hk', 0, .01)]  # MB_WIDE
D, DD = 30, 36

def sig(z): return 1 / (1 + np.exp(-z))
def softplus(z): return np.log1p(np.exp(z))

def build_params(g):
    g = np.clip(np.asarray(g, np.float64), -3.999, 3.999)
    p = dict(av=sig(g[0]), aa=sig(g[1]), ba=softplus(g[2]) * .3, ax=sig(g[3]), ay=sig(g[4]), ac=sig(g[5]) * .1 + .9, ae=sig(g[6]),
             eta=10 ** (np.clip(g[7], -4, 2) - 2), wus=softplus(g[8]) * 2, w0=sig(g[9]))
    th = g[10:26]; ph = g[26:30]; q = g[D:DD]
    dend = dict(b=softplus(q[0]), h=softplus(q[1]) * 2, a=sig(q[2]), k=softplus(q[3]) * 4, c=softplus(q[4]) + .1, wd=softplus(q[5]) + .1)
    L = {n: a + b * sig(g[DD + i]) for i, (n, a, b) in enumerate(LAYER)}
    L['K'], L['fan'], L['finh'] = round(L['K']), round(L['fan']), round(L['finh']); L['gapl'] = 10 ** L.pop('lgapl')
    e = g[53:58]; on = lambda z: 1.5 * max(0., 2 * sig(z) - 1)
    pl = dict(gpl=on(e[0]), ap=.9 + .099 * sig(e[1]), kih=2 * sig(e[2]), gti=3 * sig(e[4]))   # wrec (e[3]) must be off at E0
    assert on(e[3]) == 0
    r = lambda x: int(np.floor(x * Q + .5))
    P = {k: r(v) for k, v in p.items() if k != 'eta'}; P['eta_q32'] = int(np.floor(p['eta'] * 2**32 + .5))
    P.update({k: r(L[k]) for k in ('thr', 'ginh', 'akc', 'hk', 'gapl')}); P.update(K=L['K'], fan=L['fan'], finh=L['finh'])
    P.update({k: r(v) for k, v in pl.items()}); P['b'] = r(dend['b'])
    u = np.arange(16384) * 256 / Q
    F = dend['b'] * u + dend['h'] * (dend['a'] * sig(dend['k'] * (u - dend['c'])) + (1 - dend['a']) * np.exp(-((u - dend['c']) / dend['wd']) ** 2))
    LUT = np.floor(F * Q + .5).astype(np.int64)
    TH = np.array([r(x) for x in th], np.int64); PH = np.array([r(x) for x in ph], np.int64)
    return P, TH, PH, LUT, dict(float=dict(p, **L, **pl, **{'dend_' + k: v for k, v in dend.items()}))

# ---------------- kernel ----------------
G1, G2, G3 = np.uint64(0x9E3779B97F4A7C15), np.uint64(0xBF58476D1CE4E5B9), np.uint64(0x94D049BB133111EB)
@nb.njit(inline='always')
def rng32(seed, tile, tick, i):
    z = np.uint64(seed) ^ (np.uint64(tile) << np.uint64(48)) ^ (np.uint64(tick) << np.uint64(20)) ^ np.uint64(i)
    z = z + G1
    z = (z ^ (z >> np.uint64(30))) * G2
    z = (z ^ (z >> np.uint64(27))) * G3
    z = z ^ (z >> np.uint64(31))
    return np.int64(z >> np.uint64(32))

@nb.njit(inline='always')
def m16(a, b): return (a * b + 32768) >> 16

@nb.njit
def stable_order(keys):
    return np.argsort(keys, kind='mergesort')

@nb.njit
def life(pv, TH, PH, LUT, seed, s, N, cue_q, gap, decoy, burst, ntr, last, plast, hash_out, T_fixed=0):
    """one world. pv = int64 param vector (see PV order). returns (pass flag, events, bytes, ticks). hash_out [ntr,6]: if not empty,
    the full state is written to state buffers per trial for hashing outside (returned via snap)."""
    K, fan, finh = pv[0], pv[1], pv[2]
    thr, ginh, akc, hk, gapl = pv[3], pv[4], pv[5], pv[6], pv[7]
    gpl, ap, kih, gti = pv[8], pv[9], pv[10], pv[11]
    av, aa, ba, ax, ay, ac, ae, wus, w0, eta, bq = pv[12], pv[13], pv[14], pv[15], pv[16], pv[17], pv[18], pv[19], pv[20], pv[21], pv[22]
    thmin = -m16(58982, thr)
    # ---- birth (tick 0) ----
    keys = np.empty(N, np.int64)
    for n in range(N): keys[n] = rng32(seed, s, 0, 2_000_000 + n)
    order = stable_order(keys)
    lineA = np.zeros(N, np.int64); lineB = np.zeros(N, np.int64); lineD = np.zeros(N, np.int64)
    for j in range(N):
        n = order[j]
        if j < 10: lineA[n] = 1
        elif j < 20: lineB[n] = 1
        else: lineD[n] = 1
    claw = np.zeros((KMAX, N), np.int64)               # +Q exc, -ginh inh, 0 none   (claw[k, n])
    ck = np.empty(N, np.int64)
    for k in range(KMAX):                              # v0.2 clarif. (Aster): claws/contacts for all KMAX; dead cells never fire
        for n in range(N): ck[n] = rng32(seed, s, 0, 5_000_000 + k * N + n)
        o = stable_order(ck)
        for j in range(N):
            if j < fan: claw[k, o[j]] = Q
            elif j < fan + finh: claw[k, o[j]] = -ginh
    w = np.zeros(KMAX, np.int64); xbar = np.zeros(KMAX, np.int64); e = np.zeros(KMAX, np.int64)
    for k in range(KMAX):
        w[k] = m16(w0, 32768 + (rng32(seed, s, 0, 4_000_000 + k) >> 16))
    v = np.zeros(KMAX, np.int64); dth = np.zeros(KMAX, np.int64); h = np.zeros(KMAX, np.int64); sp = np.zeros(KMAX, np.int64)
    u = np.zeros(KMAX, np.int64); ti = np.zeros(KMAX // TILE, np.int64); x = np.zeros(N, np.int64)
    apl = 0; ov = 0; oa = 0; ybar = 0; c = 0
    neg = (s % 2) == 0
    us = 20 + gap if gap > 0 else 15; T = T_fixed if T_fixed > 0 else us + 20; Tc = 20
    tick = 0; events = 0; nbytes = 0
    rr = np.zeros(ntr, np.int64); tt = np.zeros(ntr, np.int64)
    snaps = np.zeros((hash_out, 4 + 7 * KMAX + 8), np.int64) if hash_out >= 0 else np.zeros((2, ntr), np.int64)
    bg_q = np.int64(np.floor(.02 * 4294967296.0 + .5)); cue_qq = np.int64(np.floor(cue_q * 4294967296.0 + .5))
    for tr in range(ntr):
        tick += 1                                      # v0.2 clarif.: birth = tick 0, first lived tick = 1
        ty = rng32(seed, s, tick, 3_000_000) % 3
        don = decoy and rng32(seed, s, tick, 3_000_001) < 2147483648
        bon = burst and rng32(seed, s, tick, 3_000_002) < 2147483648
        b0 = rng32(seed, s, tick, 3_000_003) % max(us - 10, 1)
        rew = (ty < 2) if neg else (ty == 2)
        r = 0
        for t in range(T):
            if t > 0: tick += 1
            # 1. input
            for n in range(N):
                cm = (lineA[n] if ty == 0 else (lineB[n] if ty == 1 else lineA[n] | lineB[n]))
                rq = bg_q                                  # v0.2 clarif.: integer Q32 rate sum
                if cm and t < Tc: rq += cue_qq
                if don and lineD[n] and Tc <= t < Tc + 10: rq += 1288490189
                if bon and b0 <= t < b0 + 10: rq += 987842478
                x[n] = 1 if rng32(seed, s, tick, n) < rq else 0
                events += x[n]
            food = 1 if (rew and us <= t < us + 8) else 0
            # 2. layer drive
            for k in range(KMAX): u[k] = 0
            for n in range(N):
                if x[n]:
                    for k in range(KMAX):
                        if claw[k, n] != 0: u[k] += claw[k, n]; nbytes += 1
            # 3. APL from last spikes
            nsp = 0
            for k in range(K): nsp += sp[k]
            apl = m16(32768, apl) + (nsp << 16) // K
            # 4. tile pool from last spikes
            for tl in range(KMAX // TILE):
                a = 0
                for j in range(TILE): a += sp[tl * TILE + j]
                ti[tl] = (a << 16) // 10
            # 5. layer cells in index order
            nsp = 0
            for k in range(KMAX):
                tk = ti[k // TILE]
                vk = m16(akc, v[k]) + u[k] - m16(gapl, apl) + m16(thr, m16(gpl, h[k]) - m16(gti, tk))
                sk = 1 if (k < K and vk > thr + dth[k]) else 0
                if sk: vk = 0
                v[k] = vk; sp[k] = sk; nsp += sk
                hk_ = m16(ap, h[k]) + Q * sk - m16(kih, apl + tk)
                h[k] = min(max(hk_, 0), Q)
                dk = dth[k] + m16(hk, sk * Q - 2621)
                dth[k] = min(max(dk, thmin), 20 * Q)
            events += nsp
            # 6. output cell
            uo = 0
            for k in range(K):
                if sp[k]: uo += w[k]
            idx = uo >> 8
            Fu = LUT[idx] if idx <= 16383 else LUT[16383] + m16(bq, uo - (16383 << 8))
            ov = m16(av, ov) + Fu + wus * food
            spo = 1 if ov > Q + oa else 0
            if spo: ov = 0
            oa = m16(aa, oa) + ba * spo
            events += spo
            # 7. traces + learning (dense, every contact)
            S16 = Q * spo; M16 = Q * food
            ybar = m16(ay, ybar) + S16
            c = m16(ac, c) + (Q - ac) * spo
            for k in range(KMAX):
                X = Q * sp[k]
                xb = m16(ax, xbar[k]) + X; xbar[k] = xb
                ek = m16(ae, e[k]) + m16(PH[0], m16(xb, S16)) + m16(PH[1], m16(X, ybar)) + m16(PH[2], m16(xb, ybar)) + m16(PH[3], X)
                ek = min(max(ek, -655360), 655360); e[k] = ek
                if plast:
                    wk = w[k]
                    dw = (m16(TH[0], m16(xb, S16)) + m16(TH[1], m16(X, ybar)) + m16(TH[2], m16(xb, ybar)) + m16(TH[3], X) + m16(TH[4], xb)
                          + m16(TH[5], S16) + m16(TH[6], ybar) + m16(TH[7], wk) + m16(TH[8], m16(xb, c)) + m16(TH[9], m16(m16(xb, c), c))
                          + m16(TH[10], m16(M16, ek)) + m16(TH[11], m16(M16, xb)) + m16(TH[12], m16(M16, ybar)) + m16(TH[13], M16)
                          + m16(TH[14], m16(M16, wk)) + m16(TH[15], ek))
                    prod = eta * dw
                    wk += prod >> 32
                    if (prod & 0xFFFFFFFF) > rng32(seed, s, tick, 1_000_000 + k): wk += 1
                    w[k] = min(max(wk, 0), Q)
                nbytes += 3
            if t < us: r += spo
        rr[tr] = r; tt[tr] = ty
        if hash_out < 0: snaps[0, tr] = r; snaps[1, tr] = ty
        if 0 <= tr < hash_out:
            snaps[tr, 0] = apl; snaps[tr, 1] = ov; snaps[tr, 2] = oa; snaps[tr, 3] = ybar
            o = 4
            for arr in (v, dth, h, sp, w, xbar, e):
                for k in range(KMAX): snaps[tr, o] = arr[k]; o += 1
            snaps[tr, o] = c; snaps[tr, o + 1] = tick
    # score: last `last` trials, mean spikes before food per type; d = min(rewarded) - max(unrewarded) >= 1
    m = np.zeros(3); cnt = np.zeros(3)
    for tr in range(ntr - last, ntr): m[tt[tr]] += rr[tr]; cnt[tt[tr]] += 1
    for j in range(3): m[j] = m[j] / max(cnt[j], 1.)
    if neg: d = min(m[0], m[1]) - m[2]
    else: d = m[2] - max(m[0], m[1])
    if hash_out < 0:
        wf = np.zeros((3, KMAX), np.int64)
        for k in range(KMAX): wf[2, k] = w[k]
        return 0, events, nbytes, tick, np.concatenate((snaps.ravel(), wf[2]))
    return (1 if d >= 1 else 0), events, nbytes, tick, snaps.ravel()

@nb.njit(parallel=True)
def worlds(pv, TH, PH, LUT, seed, S, N, cue_q, gap, decoy, burst, ntr, last, plast, T_fixed):
    ok = np.zeros(S, np.int64); ev = np.zeros(S, np.int64); by = np.zeros(S, np.int64); tk = np.zeros(S, np.int64)
    for s in nb.prange(S):
        a, b, c_, d, _ = life(pv, TH, PH, LUT, seed, s, N, cue_q, gap, decoy, burst, ntr, last, plast, 0, T_fixed)
        ok[s] = a; ev[s] = b; by[s] = c_; tk[s] = d
    return ok, ev, by, tk

PV = ['K', 'fan', 'finh', 'thr', 'ginh', 'akc', 'hk', 'gapl', 'gpl', 'ap', 'kih', 'gti', 'av', 'aa', 'ba', 'ax', 'ay', 'ac', 'ae', 'wus', 'w0', 'eta_q32', 'b']
CONDS = [('gap45', dict(gap=45)), ('cue10', dict(cue=.10)), ('decoy', dict(cue=.15, decoy=True)), ('burst', dict(burst=True)),
         ('cue10_dec', dict(cue=.10, decoy=True)), ('base', dict(N=20, T_fixed=50))]

GORD = ['av', 'aa', 'ba', 'ax', 'ay', 'ac', 'ae', 'wus', 'w0', 'b', 'K', 'fan', 'finh', 'thr', 'ginh', 'akc', 'hk', 'gapl', 'gpl', 'ap', 'kih', 'gti', 'eta_q32']
def load(path='ref_genome.npy', blob='aster/genome.npz'):
    P, TH, PH, LUT, info = build_params(np.load(path))
    import os
    if os.path.exists(blob):                     # spec: the genome blob built once on Aster is the ONLY law source
        z = np.load(blob); P = {k: int(z['G'][i]) for i, k in enumerate(GORD)}; TH, PH, LUT = z['TH'].astype(np.int64), z['PH'].astype(np.int64), z['LUT'].astype(np.int64)
    json.dump(dict(P=P, TH=TH.tolist(), PH=PH.tolist(), LUT_sha=hashlib.sha256(LUT.astype('<i8').tobytes()).hexdigest(), **info),
              open('params_mac.json', 'w'), indent=1, default=float)
    return np.array([P[k] for k in PV], np.int64), TH, PH, LUT

def run_cond(pv, TH, PH, LUT, seed, S, ntr, last, plast, cue=.3, gap=0, decoy=False, burst=False, N=25, T_fixed=0):
    ok, ev, by, tk = worlds(pv, TH, PH, LUT, seed, S, N, cue, gap, decoy, burst, ntr, last, plast, T_fixed)
    neg = np.arange(S) % 2 == 0
    return float(ok[neg].mean()), float(ok[~neg].mean()), int(ev.sum()), int(by.sum()), int(tk.sum())

if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'hash'
    pv, TH, PH, LUT = load()
    if mode == 'hash':
        *_, a = life(pv, TH, PH, LUT, 1, 1, 25, .3, 0, False, False, 10, 10, True, -1)   # Aster format: world 1, seed 1, N 25
        print(hashlib.sha256(a.astype('<i8').tobytes()).hexdigest())
    elif mode == 'holdout':
        S = int(sys.argv[2]) if len(sys.argv) > 2 else 256; ntr = int(sys.argv[3]) if len(sys.argv) > 3 else 90; last = max(30, ntr // 3)
        out = {}
        for i, (n, kw) in enumerate(CONDS):
            t0 = time.time()
            a = run_cond(pv, TH, PH, LUT, int(__import__("os").environ.get("SEED0", "91000000")) + 104729 * i, S, ntr, last, True, **kw)
            b = run_cond(pv, TH, PH, LUT, int(__import__("os").environ.get("SEED0", "91000000")) + 104729 * i, S, ntr, last, False, **kw)
            out[n] = dict(neg=a[0], pos=a[1], off_neg=b[0], off_pos=b[1], events=a[2], bytes=a[3], ticks=a[4], sec=round(time.time() - t0, 1))
            print(n, json.dumps(out[n]), flush=True)
        json.dump(dict(S=S, ntr=ntr, last=last, res=out), open(f'e0_holdout_mac_S{S}_{ntr}.json', 'w'), indent=1)
    elif mode == 'speed':
        run_cond(pv, TH, PH, LUT, 7, 2, 2, 2, True)             # compile
        for S in (1, 15):
            t0 = time.time(); a = run_cond(pv, TH, PH, LUT, 7, S, 20, 10, True); dt = time.time() - t0
            print(json.dumps(dict(worlds=S, ticks_per_s=round(a[4] / dt), events_per_s=round(a[2] / dt), ns_per_byte=round(dt / max(a[3], 1) * 1e9, 3))))
