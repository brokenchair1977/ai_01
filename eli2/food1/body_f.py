# ELI2 E0, x86 port (12-09). Integer machine body per eli2_kernel_spec.md v0.2 (§5 overrides): every state is i32 Q16, int64 math,
# mulR16 rounding, counter RNG (splitmix64) so ports on other machines can be bit-exact. No torch, no float in the tick.
# genome.npz (built by genome_build.py from the float reference) holds the integer law; the body reads only that.
import sys, json, hashlib, numpy as np
from numba import njit, prange

M64 = (1 << 64) - 1

@njit(inline='always')
def rng32(seed, tile, tick, i):
    z = (np.uint64(seed) ^ (np.uint64(tile) << np.uint64(48)) ^ (np.uint64(tick) << np.uint64(20)) ^ np.uint64(i))
    z = z + np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    return np.int64(z >> np.uint64(32))

@njit(inline='always')
def m16(a, b):
    return (np.int64(a) * np.int64(b) + 32768) >> 16

@njit(inline='always')
def clamp(x, lo, hi):
    return lo if x < lo else (hi if x > hi else x)

@njit(cache=True)
def birth(s, seed, G, N, epoch):
    """line order (re-drawn per epoch = the world's meaning reshuffles), claws, weights. epoch 0 = E0 birth."""
    fan, finh, ginh, w0 = G[11], G[12], G[14], G[8]
    KMAX = 600
    key = np.empty(N, np.int64)
    for n in range(N): key[n] = rng32(seed, s, 0, 2_000_000 + epoch * 1000 + n)
    order = np.argsort(key, kind='mergesort')
    lines = np.zeros((3, N), np.int64)                                  # A, B, decoy
    for r in range(N):
        n = order[r]
        lines[0 if r < 10 else (1 if r < 20 else 2), n] = 1
    Wc = np.zeros((KMAX, N), np.int64)
    ck = np.empty(N, np.int64)
    for k in range(KMAX):
        for n in range(N): ck[n] = rng32(seed, s, 0, 5_000_000 + k * N + n)
        o = np.argsort(ck, kind='mergesort')
        for r in range(N):
            if r < fan: Wc[k, o[r]] = 65536
            elif r < fan + finh: Wc[k, o[r]] = -ginh
    w = np.empty(KMAX, np.int64)
    for k in range(KMAX): w[k] = m16(w0, 32768 + (rng32(seed, s, 0, 4_000_000 + k) >> 16))
    U = np.zeros((7, KMAX), np.int64)                                   # v, dth, h, sp, spl, xbar, e
    sc = np.zeros(8, np.int64)                                          # vo, ao, ybar, c, apl, tick, events, touched
    return lines, Wc, w, U, sc

@njit(cache=True)
def trials(s, seed, G, TH, PH, LUT, N, cue_q32, bg_q32, gap, decoy, burst, ntr, T_fixed, plast, lines, Wc, w, U, sc, resp, types, hv, fm):
    # fm = food mode: [mode, p1, p2]. 0 SIGNAL (E0: drive+law), 1 ENERGY (drive only), 2 CYCLES (extra substeps in window),
    #      3 COMMIT (weight changes kept only on fed trials), 4 QUIET (fed window quiet, unfed window noisy), 5 NONE
    av, aa, ba, ax, ay, ac, ae, wus, bsl = G[0], G[1], G[2], G[3], G[4], G[5], G[6], G[7], G[9]
    K, thr, akc, hk, gapl = G[10], G[13], G[15], G[16], G[17]
    gpl, ap, kih, gti, eta = G[18], G[19], G[20], G[21], G[22]
    KMAX = 600; NT = KMAX // 10
    neg = (s % 2) == 0
    v, dth, h, sp, spl, xbar, e = U[0], U[1], U[2], U[3], U[4], U[5], U[6]
    vo, ao, ybar, c, apl, tick, events, touched = sc[0], sc[1], sc[2], sc[3], sc[4], sc[5], sc[6], sc[7]
    lineA, lineB, lineD = lines[0], lines[1], lines[2]
    x = np.zeros(N, np.int64); u = np.zeros(KMAX, np.int64); ti = np.zeros(NT, np.int64)
    us = 20 + gap if gap > 0 else 15
    T = T_fixed if T_fixed > 0 else us + 20
    wsave = w.copy()
    for tr in range(ntr):
        tick += 1
        if fm[0] == 3:
            for k in range(KMAX): wsave[k] = w[k]
        ty = rng32(seed, s, tick, 3_000_000) % 3
        don = 1 if (decoy and rng32(seed, s, tick, 3_000_001) < 2147483648) else 0
        bon = 1 if (burst and rng32(seed, s, tick, 3_000_002) < 2147483648) else 0
        b0 = rng32(seed, s, tick, 3_000_003) % max(us - 10, 1)
        rew = 1 if ((ty < 2) == neg) else 0                               # NEG worlds: A,B fed; POS worlds: A+B fed
        r = np.int64(0)
        for t in range(T):
            if t > 0: tick += 1
            # 1. input
            for n in range(N):
                mk = lineA[n] if ty == 0 else (lineB[n] if ty == 1 else (lineA[n] | lineB[n]))
                rate = bg_q32
                if t < 20 and mk: rate += cue_q32
                if don and lineD[n] and 20 <= t < 30: rate += 1288490189           # .3
                if bon and b0 <= t < b0 + 10: rate += 987842478                    # .23
                if fm[0] == 4 and us <= t < us + 8: rate = 0 if rew else rate + fm[1]
                x[n] = 1 if rng32(seed, s, tick, n) < rate else 0
                events += x[n]
            food = 65536 if (rew and us <= t < us + 8) else 0
            fd = food if (fm[0] == 0 or fm[0] == 1 or fm[2] == 1) else 0                      # food reaching the output as drive
            fl = food if fm[0] == 0 else 0                                       # food read by the learning law
            nsub = 1 + fm[1] if (fm[0] == 2 and food > 0) else 1
            for sub in range(nsub):
                # 2. layer drive
                for k in range(KMAX):
                    acc = np.int64(0)
                    for n in range(N):
                        if x[n]: acc += Wc[k, n]
                    u[k] = acc
                touched += KMAX * N
                # 3-4. pools from last tick
                nsl = np.int64(0)
                for k in range(KMAX): nsl += spl[k]
                apl = m16(32768, apl) + (nsl << 16) // K
                for tt in range(NT):
                    a_ = np.int64(0)
                    for j in range(10): a_ += spl[tt * 10 + j]
                    ti[tt] = (a_ << 16) // 10
                # 5. layer cells
                nsp = np.int64(0)
                for k in range(KMAX):
                    tk = ti[k // 10]
                    vk = m16(akc, v[k]) + u[k] - m16(gapl, apl) + m16(thr, m16(gpl, h[k]) - m16(gti, tk))
                    f_ = 1 if (k < K and vk > thr + dth[k]) else 0
                    if f_: vk = 0
                    v[k] = vk; sp[k] = f_; nsp += f_
                    hk_ = h[k]
                    if len(G) > 23 and G[23] != 0 and u[k] > 0: hk_ = hk_ - m16(G[23], hk_)   # iPad N4 input-reset (G[23] = rst; absent = E0)
                    h[k] = clamp(m16(ap, hk_) + 65536 * f_ - m16(kih, apl + tk), 0, 65536)
                    dth[k] = clamp(dth[k] + m16(hk, f_ * 65536 - 2621), -m16(58982, thr), 20 * 65536)
                events += nsp
                # 6. output cell
                uo = np.int64(0)
                for k in range(KMAX):
                    if sp[k]: uo += w[k]
                idx = uo >> 8
                fo = LUT[idx] if idx <= 16383 else LUT[16383] + m16(bsl, uo - (16383 << 8))
                vo = m16(av, vo) + fo + m16(wus, fd)
                spo = 1 if vo > 65536 + ao else 0
                if spo: vo = 0
                ao = m16(aa, ao) + m16(ba, spo * 65536)
                events += spo
                if t < us and sub == 0: r += spo
                # 7. traces + learning
                ybar = m16(ay, ybar) + 65536 * spo
                c = m16(ac, c) + (65536 - ac) * spo
                for k in range(KMAX):
                    xk = 65536 * sp[k]
                    xb = m16(ax, xbar[k]) + xk; xbar[k] = xb
                    if len(G) > 24 and G[24] != 0: xb = xb + m16(G[24], h[k])       # iPad N5 learning gate (G[24] = gl): held unit stays eligible
                    so = 65536 * spo
                    ek = m16(ae, e[k]) + m16(PH[0], m16(xb, so)) + m16(PH[1], m16(xk, ybar)) + m16(PH[2], m16(xb, ybar)) + m16(PH[3], xk)
                    ek = clamp(ek, -655360, 655360); e[k] = ek
                    if plast:
                        wk = w[k]
                        dw = (m16(TH[0], m16(xb, so)) + m16(TH[1], m16(xk, ybar)) + m16(TH[2], m16(xb, ybar)) + m16(TH[3], xk)
                              + m16(TH[4], xb) + m16(TH[5], so) + m16(TH[6], ybar) + m16(TH[7], wk)
                              + m16(TH[8], m16(xb, c)) + m16(TH[9], m16(m16(xb, c), c)) + m16(TH[10], m16(fl, ek))
                              + m16(TH[11], m16(fl, xb)) + m16(TH[12], m16(fl, ybar)) + m16(TH[13], fl)
                              + m16(TH[14], m16(fl, wk)) + m16(TH[15], ek))
                        prod = eta * dw
                        dlt = prod >> 32
                        if (prod & 0xFFFFFFFF) > rng32(seed, s, tick, 1_000_000 + k + sub * 600): dlt += 1
                        wn = wk + dlt
                        if hv[0] == 1:
                            pr = hv[1] * (G[8] - wn); ld = pr >> 32
                            if (pr & 0xFFFFFFFF) > rng32(seed, s, tick, 6_500_000 + k + sub * 600): ld += 1
                            wn += ld
                        w[k] = clamp(wn, 0, 65536)
                touched += KMAX
                for k in range(KMAX): spl[k] = sp[k]
        if fm[0] == 3 and rew == 0:
            for k in range(KMAX): w[k] = wsave[k]
        resp[tr] = r; types[tr] = ty
        if hv[0] == 2:
            tot = 0
            for k in range(KMAX): tot += w[k]
            if tot > hv[2]:
                for k in range(KMAX): w[k] = (w[k] * hv[2]) // tot
    sc[0], sc[1], sc[2], sc[3], sc[4], sc[5], sc[6], sc[7] = vo, ao, ybar, c, apl, tick, events, touched

@njit(cache=True)
def world_life(s, seed, G, TH, PH, LUT, N, cue_q32, bg_q32, gap, decoy, burst, ntr, T_fixed, plast, hv, fm):
    lines, Wc, w, U, sc = birth(s, seed, G, N, 0)
    resp = np.zeros(ntr, np.int64); types = np.zeros(ntr, np.int64)
    trials(s, seed, G, TH, PH, LUT, N, cue_q32, bg_q32, gap, decoy, burst, ntr, T_fixed, plast, lines, Wc, w, U, sc, resp, types, hv, fm)
    return resp, types, sc[6], sc[7], w

@njit(parallel=True, cache=True)
def run_worlds(S, seed, G, TH, PH, LUT, N, cue_q32, bg_q32, gap, decoy, burst, ntr, T_fixed, plast, hv, fm):
    R = np.zeros((S, ntr), np.int64); Y = np.zeros((S, ntr), np.int64); EV = np.zeros(S, np.int64); TO = np.zeros(S, np.int64)
    for s in prange(S):
        r, y, ev, to, _ = world_life(s, seed, G, TH, PH, LUT, N, cue_q32, bg_q32, gap, decoy, burst, ntr, T_fixed, plast, hv, fm)
        R[s] = r; Y[s] = y; EV[s] = ev; TO[s] = to
    return R, Y, EV, TO

def score(R, Y, last):
    S = R.shape[0]; rr = R[:, -last:].astype(float); tt = Y[:, -last:]
    m = np.stack([np.where(tt == j, rr, 0).sum(1) / np.maximum((tt == j).sum(1), 1) for j in range(3)])   # [3,S]
    neg = np.arange(S) % 2 == 0
    Rb = np.stack([neg, neg, ~neg])
    d = np.where(Rb, m, 1e9).min(0) - np.where(~Rb, m, -1e9).max(0)
    return round(float(((d >= 1) & neg).sum() / neg.sum()), 3), round(float(((d >= 1) & ~neg).sum() / (~neg).sum()), 3)

def load(path='genome.npz'):
    z = np.load(path); return z['G'], z['TH'], z['PH'], z['LUT']

Q32 = lambda r: int(round(r * 2 ** 32))
CONDS = {  # name: (N, cue, gap, decoy, burst, T_fixed)   holdout v1 conditions + battery base
    'gap45': (25, .3, 45, 0, 0, 0), 'cue10': (25, .10, 0, 0, 0, 0), 'decoy': (25, .15, 0, 1, 0, 0), 'burst': (25, .3, 0, 0, 1, 0),
    'cue10_dec': (25, .10, 0, 1, 0, 0), 'base': (20, .3, 0, 0, 0, 50)}

if __name__ == '__main__':
    import time
    G, TH, PH, LUT = load()
    if sys.argv[1:2] == ['hash']:                     # bit-exact check: world 1, 10 trials, sha256 of response + final weights
        r, y, ev, to, w = world_life(1, 1, G, TH, PH, LUT, 25, Q32(.3), Q32(.02), 0, 0, 0, 10, 0, 1)
        print(hashlib.sha256(r.tobytes() + y.tobytes() + w.tobytes()).hexdigest()); sys.exit()
    S = int(sys.argv[1]) if len(sys.argv) > 1 else 256; out = {}
    for i, (name, (N, cue, gap, dec, bur, Tf)) in enumerate(CONDS.items()):
        row = []
        for plast in (1, 0):
            t0 = time.time()
            R, Y, EV, TO = run_worlds(S, 93_000_000 + 104729 * i, G, TH, PH, LUT, N, Q32(cue), Q32(.02), gap, dec, bur, 90, Tf, plast)
            row += list(score(R, Y, 30)); dt = time.time() - t0
        out[name] = dict(neg_pos=row[:2], off=row[2:], sec=round(dt, 1), events_per_s=int(EV.sum() / dt), bytes_touched=int(TO.sum()))
        print(name, json.dumps(out[name]), flush=True)
    json.dump(out, open(f'e0_scores_S{S}.json', 'w'), indent=1)
