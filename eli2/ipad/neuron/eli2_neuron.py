# iPad neuron variants (N4/N1c). Generated from eli2_body.py (E0) + extra genes X = [rst Q16, gg Q16, shift bits, gl Q16, go Q16, tz 0/1, det 0/1]; X = 0 is the exact E0 law.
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

@njit(inline='always')
def mtz(a, b):
    # E1: decay rounded toward zero, so quiet traces reach exactly 0 (no +-0.5/(1-a) dead band)
    return (np.int64(a) * b) >> 16 if b >= 0 else -((np.int64(a) * (-b)) >> 16)

@njit(cache=True, inline='always')
def floor_(x, mode, F):
    # TRACE FLOOR (iPad 12-10): mode 1 subtractive (x -> sign(x) max(|x|-F, 0)), mode 2 hard cut (|x| < F -> 0), 0 = off
    if mode == 1:
        if x > F: return x - F
        if x < -F: return x + F
        return np.int64(0)
    if mode == 2 and -F < x < F: return np.int64(0)
    return x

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
def trials(s, seed, G, TH, PH, LUT, N, cue_q32, bg_q32, gap, decoy, burst, ntr, T_fixed, plast, lines, Wc, w, U, sc, resp, types, X):
    av, aa, ba, ax, ay, ac, ae, wus, bsl = G[0], G[1], G[2], G[3], G[4], G[5], G[6], G[7], G[9]
    K, thr, akc, hk, gapl = G[10], G[13], G[15], G[16], G[17]
    gpl, ap, kih, gti, eta = G[18], G[19], G[20], G[21], G[22]
    KMAX = 600; NT = KMAX // 10
    rst, gg, shf, gl, go, tz, det = X[0], X[1], X[2], X[3], X[4], X[5], X[6]
    thP, thS, thA = X[7], X[8], X[9]
    flm = X[10] if X.shape[0] > 10 else 0; flF = X[11] if X.shape[0] > 11 else 0     # TRACE FLOOR mode, F (LSB) on xbar and e
    flh = X[13] if X.shape[0] > 13 else 0                                  # H FLOOR (iPad 12-11): subtractive floor F (LSB) on the plateau h's decay
    awk = X[12] if X.shape[0] > 12 else 0                                  # diagnostic: touched counts AWAKE contacts (xbar|e != 0)                                       # THRUM: period (0=off), rate scale flag, as-needed mode (1: spike|food, 2: food only)
    rem = np.zeros(KMAX, np.int64)                                         # E2: per-contact carry (low 32 bits of a Q48 weight)
    neg = (s % 2) == 0
    v, dth, h, sp, spl, xbar, e = U[0], U[1], U[2], U[3], U[4], U[5], U[6]
    vo, ao, ybar, c, apl, tick, events, touched = sc[0], sc[1], sc[2], sc[3], sc[4], sc[5], sc[6], sc[7]
    lineA, lineB, lineD = lines[0], lines[1], lines[2]
    x = np.zeros(N, np.int64); u = np.zeros(KMAX, np.int64); ti = np.zeros(NT, np.int64)
    us = 20 + gap if gap > 0 else 15
    T = T_fixed if T_fixed > 0 else us + 20
    for tr in range(ntr):
        tick += 1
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
                x[n] = 1 if rng32(seed, s, tick, n) < rate else 0
                events += x[n]
            food = 65536 if (rew and us <= t < us + 8) else 0
            # 2. layer drive
            for k in range(KMAX):
                acc = np.int64(0)
                for n in range(N):
                    if x[n]: acc += Wc[k, n]
                u[k] = acc
            if not awk: touched += KMAX * N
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
                if gg != 0 and u[k] > 0: vk += m16(m16(gg, h[k]), u[k])          # N4 gate: held unit amplifies its own input
                f_ = 1 if (k < K and vk > thr + dth[k]) else 0
                if f_: vk = 0
                v[k] = vk; sp[k] = f_; nsp += f_
                hk_ = h[k]
                if rst != 0 and u[k] > 0: hk_ = hk_ - m16(rst, hk_)               # N4 input-reset: own claws see input -> let go
                hdec = (hk_ - (hk_ >> shf)) if shf > 0 else (mtz(ap, hk_) if tz else m16(ap, hk_))            # N1c shift decay
                if flh != 0: hdec = floor_(hdec, 1, flh)
                h[k] = clamp(hdec + 65536 * f_ - m16(kih, apl + tk), 0, 65536)
                dth[k] = clamp(dth[k] + m16(hk, f_ * 65536 - 2621), -m16(58982, thr), 20 * 65536)
            events += nsp
            # 6. output cell
            uo = np.int64(0)
            for k in range(KMAX):
                if sp[k]: uo += w[k]
                if go != 0: uo += m16(m16(go, h[k]), w[k])                       # N5b: a held unit drives its output contact without firing
            idx = uo >> 8
            fo = LUT[idx] if idx <= 16383 else LUT[16383] + m16(bsl, uo - (16383 << 8))
            vo = m16(av, vo) + fo + m16(wus, food)
            spo = 1 if vo > 65536 + ao else 0
            if spo: vo = 0
            ao = m16(aa, ao) + m16(ba, spo * 65536)
            events += spo
            if t < us: r += spo
            # 7. traces + learning
            ybar = m16(ay, ybar) + 65536 * spo
            c = m16(ac, c) + (65536 - ac) * spo
            learn_now = True
            if thP > 0 and (tick % thP) != 0: learn_now = False                     # periodic Queen thrum
            if thA == 1 and spo == 0 and food == 0: learn_now = False               # as-needed: something happened
            if thA == 2 and food == 0: learn_now = False                            # as-needed: food only
            for k in range(KMAX):
                xk = 65536 * sp[k]
                xd = mtz(ax, xbar[k]) if tz else m16(ax, xbar[k])
                if flm != 0: xd = floor_(xd, flm, flF)
                xb = xd + xk; xbar[k] = xb
                if gl != 0: xb = xb + m16(gl, h[k])                               # N5a: a held unit stays ELIGIBLE (learning only, not drive)
                so = 65536 * spo
                ed = mtz(ae, e[k]) if tz else m16(ae, e[k])
                if flm != 0: ed = floor_(ed, flm, flF)
                ek = ed + m16(PH[0], m16(xb, so)) + m16(PH[1], m16(xk, ybar)) + m16(PH[2], m16(xb, ybar)) + m16(PH[3], xk)
                ek = clamp(ek, -655360, 655360); e[k] = ek
                if plast and learn_now:
                    wk = w[k]
                    dw = (m16(TH[0], m16(xb, so)) + m16(TH[1], m16(xk, ybar)) + m16(TH[2], m16(xb, ybar)) + m16(TH[3], xk)
                          + m16(TH[4], xb) + m16(TH[5], so) + m16(TH[6], ybar) + m16(TH[7], wk)
                          + m16(TH[8], m16(xb, c)) + m16(TH[9], m16(m16(xb, c), c)) + m16(TH[10], m16(food, ek))
                          + m16(TH[11], m16(food, xb)) + m16(TH[12], m16(food, ybar)) + m16(TH[13], food)
                          + m16(TH[14], m16(food, wk)) + m16(TH[15], ek))
                    prod = eta * dw * (thP if (thS and thP > 0) else 1)
                    if det:                                                    # E2: deterministic carry, no per-tick random rounding
                        tot = clamp((wk << 32) + rem[k] + prod, 0, 65536 << 32)
                        w[k] = tot >> 32; rem[k] = tot & 0xFFFFFFFF
                    else:
                        dlt = prod >> 32
                        if (prod & 0xFFFFFFFF) > rng32(seed, s, tick, 1_000_000 + k): dlt += 1
                        w[k] = clamp(wk + dlt, 0, 65536)
            touched += KMAX
            if awk:
                touched -= KMAX
                for k in range(KMAX):
                    if xbar[k] != 0 or e[k] != 0: touched += 1
            for k in range(KMAX): spl[k] = sp[k]
        resp[tr] = r; types[tr] = ty
    sc[0], sc[1], sc[2], sc[3], sc[4], sc[5], sc[6], sc[7] = vo, ao, ybar, c, apl, tick, events, touched

@njit(cache=True)
def world_life(s, seed, G, TH, PH, LUT, N, cue_q32, bg_q32, gap, decoy, burst, ntr, T_fixed, plast, X):
    lines, Wc, w, U, sc = birth(s, seed, G, N, 0)
    resp = np.zeros(ntr, np.int64); types = np.zeros(ntr, np.int64)
    trials(s, seed, G, TH, PH, LUT, N, cue_q32, bg_q32, gap, decoy, burst, ntr, T_fixed, plast, lines, Wc, w, U, sc, resp, types, X)
    return resp, types, sc[6], sc[7], w

@njit(parallel=True, cache=True)
def run_worlds(S, seed, G, TH, PH, LUT, N, cue_q32, bg_q32, gap, decoy, burst, ntr, T_fixed, plast, X):
    R = np.zeros((S, ntr), np.int64); Y = np.zeros((S, ntr), np.int64)
    for s in prange(S):
        r, y, ev, to, _ = world_life(s, seed, G, TH, PH, LUT, N, cue_q32, bg_q32, gap, decoy, burst, ntr, T_fixed, plast, X)
        R[s] = r; Y[s] = y
    return R, Y

X_OFF = np.zeros(10, np.int64)
