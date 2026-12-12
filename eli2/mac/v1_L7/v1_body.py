# v1_003 (chat 14, 12-11): + LIVING TISSUE laws (gr/ts/tsc, off by default = v1_002 body). Readout/writes see LIVE contacts only.
# ELI v1 body (Mac 12-11): mtq_mem generalised to NO output groups (osx output state), race readout with mutual inhibition (rd=1),
# depress-only / spread-potentiation strong write, exploration fatigue, k-winners sparse layer, word pattern table. rd=0,NO=2 == mtq_mem.
# MEM tiles (Mac 12-11): mtq_cap + lock[M,2,KMAX] (lockm 2 recon) + bidirectional strong write (tfb) + tact[M] active tiles, twr[M] tiles taking strong writes.
# Mac 12-11: mtq_body + capacity item world (nitems) + route (a) third factor (tfS), as in cap/pure_body.py. Defaults 0 = original.
# DCR multi-tile body (chat 14, 12-10). The Mac STAY0c/EQ2 reward-free world (s0c_body.py) on M tiles of 600 cells.
# Tile 0 = s0c birth exactly; tiles 1.. get their own claws/w0 (rng ranges as mt_body); axon projections Wp (fp claws on P lines, delay D,
# inhibitory fraction pinh), as mt_body. Both output cells sum over all tiles. No food, no reward: the food law terms are zero.
# Gates (timing only, never read context/action/consequence): 0 none | 1 ACTIVITY per tile (tile spikes > tile pool apl) | 3 YOKED:
# random timing, per-trial budget of ACTUAL nonzero w changes (whole body), q paced over remaining tile-ticks, deficit carried, random
# contact order each tick. eta scale via G[22] outside. M=1, P=0, gate 0 is checked bit-exact against s0c_body (selftest below).
# Delay episodes (dly=1): bg on all lines, no ctx cue, no consequence window, no action.
import sys, os, numpy as np
from numba import njit, prange
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'CELL_EVO', 'MAC_EXCHANGE', 'from_mac')); sys.path.insert(0, os.path.join(HERE, '..', '..', 'CELL_EVO', 'MAC_EXCHANGE'))
import s0c_body as Q
rng32, m16, clamp, KMAX = Q.rng32, Q.m16, Q.clamp, Q.KMAX

@njit(cache=True)
def birth(s, seed, G, N, M, P, fp, D, pinh, NO=2):
    role, Wc0, w0a, U0, E0, sc = Q.birth(s, seed, G, N)
    fan, finh, ginh, w0 = G[11], G[12], G[14], G[8]
    Wc = np.zeros((M, KMAX, N), np.int64); w = np.zeros((M, NO, KMAX), np.int64); Wc[0] = Wc0; w[0, :2] = w0a; ck = np.empty(N, np.int64)
    for j in range(2, NO):
        for k in range(KMAX): w[0, j, k] = m16(w0, 32768 + (rng32(seed, s, 0, 4_000_000 + 1000 * j + k) >> 16))
    for t in range(1, M):
        for k in range(KMAX):
            for n in range(N): ck[n] = rng32(seed, s, 0, 5_000_000 + t * 15_000 + k * N + n)
            o = np.argsort(ck, kind='mergesort')
            for r in range(N):
                if r < fan: Wc[t, k, o[r]] = 65536
                elif r < fan + finh: Wc[t, k, o[r]] = -ginh
        for j in range(NO):
            for k in range(KMAX): w[t, j, k] = m16(w0, 32768 + (rng32(seed, s, 0, 4_000_000 + t * 10_000 + 1000 * j + k) >> 16))
    src = np.zeros((M, max(P, 1), 2), np.int64)
    for t in range(M):
        for q in range(P):
            st = rng32(seed, s, 0, 8_600_000 + t * 1000 + q) % max(M - 1, 1)
            src[t, q, 0] = st + 1 if (M > 1 and st >= t) else (st if M > 1 else 0)
            src[t, q, 1] = rng32(seed, s, 0, 8_700_000 + t * 1000 + q) % G[10]
    Wp = np.zeros((M, KMAX, max(P, 1)), np.int64); cq = np.empty(max(P, 1), np.int64)
    if P > 0:
        for t in range(M):
            for k in range(KMAX):
                for q in range(P): cq[q] = rng32(seed, s, 0, 8_800_000 + t * 100_000 + k * P + q)
                o = np.argsort(cq[:P], kind='mergesort')
                for r in range(min(fp, P)): Wp[t, k, o[r]] = -G[14] if (rng32(seed, s, 0, 8_900_000 + t * 100_000 + k * P + o[r]) & 0xFFFF) < pinh else 65536
    U = np.zeros((M, 6, KMAX), np.int64); E = np.zeros((M, NO, KMAX), np.int64)
    scm = np.zeros((M, 2), np.int64)          # per tile: apl, (unused)
    buf = np.zeros((D + 1, M, KMAX), np.int64)
    osx = np.zeros((5, NO), np.int64)
    for j in range(2): osx[0, j] = sc[j]; osx[1, j] = sc[2 + j]; osx[2, j] = sc[4 + j]; osx[3, j] = sc[6 + j]
    return role, Wc, w, U, E, sc, src, Wp, buf, scm, osx

@njit(cache=True)
def decide(drv, first, rd, r):
    """rd 0: old drive comparison (NO=2 identical to mtq). rd 1: race: the first output group to fire in t 15-24 (mutual inhibition
    makes it usually the only one) is the motor act; if none fired, a random group (tie=1)."""
    NO = drv.shape[0]
    if rd >= 1 or rd < 0:
        if first >= 0: return first, 0
        return r % NO, 1
    mx = drv[0]
    for j in range(1, NO):
        if drv[j] > mx: mx = drv[j]
    nt = 0
    for j in range(NO):
        if drv[j] == mx: nt += 1
    if nt == 1:
        for j in range(NO):
            if drv[j] == mx: return j, 0
    tied = np.empty(nt, np.int64); c = 0
    for j in range(NO):
        if drv[j] == mx: tied[c] = j; c += 1
    if nt == 2: return (tied[1] if r < 2147483648 else tied[0]), 1
    return tied[r % nt], 1

@njit(cache=True)
def kwta(vv, ff, dth, thr, kw):
    nc = 0
    for k in range(ff.shape[0]):
        if ff[k] == 1: nc += 1
    if nc <= kw: return
    mg = np.empty(nc, np.int64); c = 0
    for k in range(ff.shape[0]):
        if ff[k] == 1: mg[c] = vv[k] - thr - dth[k]; c += 1
    cut = np.sort(mg)[nc - kw]; kept = 0
    for k in range(ff.shape[0]):
        if ff[k] == 1:
            if vv[k] - thr - dth[k] > cut: kept += 1
            else: ff[k] = 0
    for k in range(ff.shape[0]):
        if ff[k] == 0 and vv[k] - thr - dth[k] == cut and k < ff.shape[0] and kept < kw and vv[k] > thr + dth[k]: ff[k] = 1; kept += 1

@njit(cache=True)
def episode(s, seed, G, TH, PH, LUT, N, cue, bg, role, Wc, w, U, E, sc, src, Wp, buf, scm, ctx, pres_out, plast, short, dly, M, P, D,
            gmode, budget, st, out, tfS=0, nitems=0, homeo=1, lock=np.zeros((1, 2, 1), np.int64), lockm=0, tfb=0, tact=np.ones(1, np.int64), twr=np.ones(1, np.int64), osx=np.zeros((5, 2), np.int64), rd=0, ginhO=0, fat=0, kw=0, patt=np.zeros((1, 1), np.int64), lcaL=0, lcaB=0, lcaP=0, rs=15, kcm=0, kro=0, kt=0, silent=0, kpg=0, topk=0, lR=1, gr=np.zeros(1, np.int64), ts=np.zeros((4, 1, 2, 1), np.int64), tsc=np.zeros(8, np.int64)):
    """st: [used this trial, carry, cum_updates, cum_open, open, tile-ticks, head]. out: [action, mode, tie]"""
    av, aa, ba, ax, ay, ac, ae = G[0], G[1], G[2], G[3], G[4], G[5], G[6]
    K, thr, akc, hk, gapl = G[10], G[13], G[15], G[16], G[17]
    gpl, ap, kih, gti, eta = G[18], G[19], G[20], G[21], G[22]
    NT = KMAX // 10; tick = sc[9]; vv = np.zeros(KMAX, np.int64); ff = np.zeros(KMAX, np.int64)
    x = np.zeros(N, np.int64); u = np.zeros(KMAX, np.int64); ti = np.zeros(NT, np.int64)
    NO = w.shape[1]; drv = np.zeros(NO, np.int64); spo = np.zeros(NO, np.int64); spp = np.zeros(NO, np.int64); acc_ = np.zeros(NO, np.int64); foj = np.zeros(NO, np.int64); first = -1; ft = -1; nf = 0; gt = np.ones(M, np.int64)
    act, mode, tie = -1, -1, 0
    tis = gr.shape[0] > 1 and gr[0] != 0
    elg = np.zeros((M, NO, KMAX), np.int64)
    km = np.ones((M, KMAX), np.int64)               # readout gate (KC law): only cells whose inputs coincide with this cue drive outputs
    if kro > 0:
        for tl in range(M):
            for k in range(KMAX):
                cn = 0
                for n in range(N):
                    if Wc[tl, k, n] > 0 and ((patt[ctx, n] > 0) if kpg else (rng32(seed, 0, ctx, 13_000_000 + n) < 1374389535)): cn += 1
                km[tl, k] = 1 if cn >= kro else 0
            if kt > 0:                                  # TILE gate: the whole tile drives outputs iff >= kt of its cells match the cue
                nm = 0
                for k in range(KMAX): nm += km[tl, k]
                for k in range(KMAX): km[tl, k] = 1 if nm >= kt else 0
    TT = 25 if short else 60
    bud = budget + st[1] if gmode == 3 else 0; used = np.int64(0); head = st[6]
    for t in range(TT):
        tick += 1
        if t == 25 and not dly:
            act, tie = decide(drv, first, rd, rng32(seed, s, tick, 7_000_000))
            mode = 0 if act == pres_out else 1
            for o2 in range(NO): osx[4, o2] = 0
            if mode == 1 and fat > 0: osx[4, act] = fat
            if mode == 1:
                for tl in range(M):
                    for k in range(KMAX): U[tl, 2, k] = 0; U[tl, 0, k] = 0; U[tl, 5, k] = 0; U[tl, 4, k] = 0
            if mode == 1 and tfS > 0:
                for tl in range(M):
                    allow = np.ones(KMAX, np.int64)
                    if topk > 0:
                        cand = np.zeros(KMAX, np.int64)
                        for k in range(KMAX):
                            if elg[tl, act, k] > 0 and (not tis or ts[0, tl, act, k] != 0):
                                cn = 0
                                for n in range(N):
                                    if Wc[tl, k, n] > 0 and ((patt[ctx, n] > 0) if kpg else (rng32(seed, 0, ctx, 13_000_000 + n) < 1374389535)): cn += 1
                                if kcm == 0 or cn >= kcm: cand[k] = elg[tl, act, k] * 4096 + (rng32(seed, s, ctx, 13_500_000 + k) & 4095)
                        oo = np.argsort(-cand); allow[:] = 0
                        for q in range(min(topk, KMAX)):
                            if cand[oo[q]] > 0: allow[oo[q]] = 1
                    for k in range(KMAX):
                        if elg[tl, act, k] > 0 and allow[k] and (twr.shape[0] < 2 or twr[tl]):
                            if lockm == 3 and lock[tl, act, k] >= lR: continue
                            if tis and ts[0, tl, act, k] == 0: continue
                            if kcm > 0:
                                cn = 0
                                for n in range(N):
                                    if Wc[tl, k, n] > 0 and ((patt[ctx, n] > 0) if kpg else (rng32(seed, 0, ctx, 13_000_000 + n) < 1374389535)): cn += 1
                                if cn < kcm: continue
                            nw = clamp(w[tl, act, k] - tfS * elg[tl, act, k], 0, 65536)
                            if lockm > 0 and nw != w[tl, act, k]: lock[tl, act, k] += 1
                            w[tl, act, k] = nw
                            for o2 in range(NO):
                                if tfb == 0 or o2 == act or (tfb == 1 and o2 != 1 - act): continue
                                if lockm == 3 and lock[tl, o2, k] >= lR: continue
                                if tis and ts[0, tl, o2, k] == 0: continue
                                pw = clamp(w[tl, o2, k] + (tfS * elg[tl, act, k] if tfb == 1 else (tfS * elg[tl, act, k]) // (NO - 1)), 0, 65536)
                                if lockm > 0 and pw != w[tl, o2, k]: lock[tl, o2, k] += 1
                                w[tl, o2, k] = pw
        for n in range(N):
            rl = role[n]
            if 25 <= t < 35 and not dly: x[n] = 0
            else:
                rate = bg
                if patt.shape[0] > 1:
                    if (not dly) and t < 15 and patt[ctx, n]: rate += cue
                elif nitems > 0:
                    if (not dly) and t < 15 and rng32(seed, 0, ctx, 13_000_000 + n) < 1374389535: rate += cue
                elif (not dly) and t < 15 and ((ctx == 0 and rl < 8) or (ctx == 1 and 8 <= rl < 16)): rate += cue
                x[n] = 1 if rng32(seed, s, tick, n) < rate else 0
        old = (head + 1) % (D + 1)
        for tl in range(M):
            if tact.shape[0] >= 2 and tact[tl] == 0: continue
            v, dth, h, sp, spl, xbar = U[tl, 0], U[tl, 1], U[tl, 2], U[tl, 3], U[tl, 4], U[tl, 5]
            for k in range(KMAX):
                acc = np.int64(0)
                for n in range(N):
                    if x[n]: acc += Wc[tl, k, n]
                for q in range(P):
                    if Wp[tl, k, q] != 0 and buf[old, src[tl, q, 0], src[tl, q, 1]]: acc += Wp[tl, k, q]
                u[k] = acc
            nsl = np.int64(0)
            for k in range(KMAX): nsl += spl[k]
            apl = m16(32768, sc[8] if tl == 0 else scm[tl, 0]) + (nsl << 16) // K
            if tl == 0: sc[8] = apl
            else: scm[tl, 0] = apl
            for tt in range(NT):
                a_ = np.int64(0)
                for j in range(10): a_ += spl[tt * 10 + j]
                ti[tt] = (a_ << 16) // 10
            nsp = np.int64(0)
            for k in range(KMAX):
                tk = ti[k // 10]
                vv[k] = m16(akc, v[k]) + u[k] - m16(gapl, apl) + m16(thr, m16(gpl, h[k]) - m16(gti, tk))
                ff[k] = 1 if (k < K and vv[k] > thr + dth[k]) else 0
            if kw > 0: kwta(vv, ff, dth, thr, kw)
            for k in range(KMAX):
                tk = ti[k // 10]; vk = vv[k]; f_ = ff[k]
                if f_: vk = 0
                v[k] = vk; sp[k] = f_; nsp += f_
                h[k] = clamp(m16(ap, h[k]) + 65536 * f_ - m16(kih, apl + tk), 0, 65536)
                if homeo: dth[k] = clamp(dth[k] + m16(hk, f_ * 65536 - 2621), -m16(58982, thr), 20 * 65536)
            if gmode == 1: gt[tl] = 1 if ((nsp << 16) // K) > apl else 0
            elif gmode == 3:
                rem = bud - used; left = (TT - t) * M - tl
                if rem <= 0: gt[tl] = 0
                else:
                    qq = (rem * st[3] * 65536) // max(st[2] * left, 1)
                    gt[tl] = 1 if (rng32(seed, s, tick, 9_200_000 + tl) & 0xFFFF) < qq else 0
            else: gt[tl] = 1
            if plast: st[4] += gt[tl]; st[5] += 1
            if plast and gt[tl]: st[3] += 1
        for j in range(NO): spp[j] = spo[j]
        nsp_o = np.int64(0)
        for j in range(NO): nsp_o += spp[j]
        for j in range(NO):
            uo = np.int64(0)
            for tl in range(M):
                for k in range(KMAX):
                    if U[tl, 3, k] and km[tl, k] and (tact.shape[0] < 2 or tact[tl]) and (silent == 0 or lock[tl, j, k] >= lR) and (not tis or ts[0, tl, j, k] != 0): uo += w[tl, j, k]
            idx = uo >> 8
            fo = LUT[idx] if idx <= 16383 else LUT[16383] + m16(G[9], uo - (16383 << 8))
            vo = m16(av, osx[0, j]) + fo - ginhO * (nsp_o - spp[j]) - (osx[4, j] if t < 25 else 0)
            s_ = 1 if vo > 65536 + osx[1, j] else 0
            if s_: vo = 0
            osx[0, j] = vo; osx[1, j] = m16(aa, osx[1, j]) + m16(ba, s_ * 65536); spo[j] = s_
            if s_ and rd >= 1 and rd - 1 <= t < 25:
                if first < 0: first = j; ft = t; nf = 1
                elif t == ft:
                    nf += 1
                    if rng32(seed, s, tick, 7_200_000 + j) < 4294967296 // nf: first = j
            if t < 25: drv[j] += fo - (osx[4, j] // 4 if rd < 0 else 0)
            foj[j] = fo - (osx[4, j] // 4 if rd < 0 else 0)
            if rd < 0 and lcaB == 0 and lcaP == 0 and rs <= t < 25 and first < 0 and drv[j] >= -rd: first = j
            if t < 25 and s_ and tfS > 0:
                for tl in range(M):
                    for k in range(KMAX):
                        if U[tl, 3, k]: elg[tl, j, k] += 1
        if (lcaB > 0 or lcaP > 0) and t < 25:                     # competing leaky accumulators with mutual inhibition (Usher-McClelland)
            tot = np.int64(0)
            for j in range(NO): tot += acc_[j]
            pool = m16(lcaP, tot)                    # shared inhibitory pool cell: sums all groups, feeds back to all
            for j in range(NO): spp[j] = max(np.int64(0), m16(lcaL, acc_[j]) + foj[j] - m16(lcaB, tot - acc_[j]) - pool)
            for j in range(NO):
                acc_[j] = spp[j]
                if rd < 0 and t >= rs and first < 0 and acc_[j] >= -rd: first = j
        for j in range(NO):
            osx[2, j] = m16(ay, osx[2, j]) + 65536 * spo[j]
            osx[3, j] = m16(ac, osx[3, j]) + (65536 - ac) * spo[j]
        for tl in range(M):
            if tact.shape[0] >= 2 and tact[tl] == 0: continue
            off = rng32(seed, s, tick, 9_300_000 + tl) % KMAX if gmode == 3 else 0
            for kk in range(KMAX):
                k = (kk + off) % KMAX
                xk = 65536 * U[tl, 3, k]
                xb = m16(ax, U[tl, 5, k]) + xk; U[tl, 5, k] = xb
                for j in range(NO):
                    so = 65536 * spo[j]; yb = osx[2, j]; cc = osx[3, j]
                    ek = m16(ae, E[tl, j, k]) + m16(PH[0], m16(xb, so)) + m16(PH[1], m16(xk, yb)) + m16(PH[2], m16(xb, yb)) + m16(PH[3], xk)
                    ek = clamp(ek, -655360, 655360); E[tl, j, k] = ek
                    if plast and gt[tl] and (gmode != 3 or used < bud) and (tact.shape[0] < 2 or tact[tl]):
                        wk = w[tl, j, k]
                        dw = (m16(TH[0], m16(xb, so)) + m16(TH[1], m16(xk, yb)) + m16(TH[2], m16(xb, yb)) + m16(TH[3], xk)
                              + m16(TH[4], xb) + m16(TH[5], so) + m16(TH[6], yb) + m16(TH[7], wk)
                              + m16(TH[8], m16(xb, cc)) + m16(TH[9], m16(m16(xb, cc), cc)) + m16(TH[15], ek))
                        prod = eta * dw; dlt = prod >> 32
                        rk = 1_000_000 + 100_000 * j + k if tl == 0 else 20_000_000 + tl * 1_000_000 + 100_000 * j + k
                        if (prod & 0xFFFFFFFF) > rng32(seed, s, tick, rk): dlt += 1
                        if lockm >= 2 and lock[tl, j, k] >= lR: dlt = 0
                        if tis and ts[0, tl, j, k] == 0: dlt = 0
                        nw = clamp(wk + dlt, 0, 65536); w[tl, j, k] = nw
                        if nw != wk: used += 1; st[2] += 1
        head = (head + 1) % (D + 1)
        for tl in range(M):
            for k in range(KMAX): U[tl, 4, k] = U[tl, 3, k]; buf[head, tl, k] = U[tl, 3, k]
    if short and act < 0:
        act, tie = decide(drv, first, rd, rng32(seed, s, tick, 7_000_000))
    sc[9] = tick; st[0] = used; st[6] = head
    if gmode == 3: st[1] = bud - used
    if tis and short == 0 and tfS > 0 and act >= 0:    # ---- LIVING TISSUE laws (v2 frozen, COIN, target-acted eligibility), per active tile ----
        for tl in range(M):
            if tact.shape[0] >= 2 and tact[tl] == 0: continue
            nel = 0
            for k in range(KMAX):
                if ts[0, tl, act, k] != 0 and elg[tl, act, k] > 0 and km[tl, k]: nel += 1
            if nel > 0:                                # L3 trophic return: finite pool split among contacts onto the output that acted
                q = gr[4] // nel if gr[4] >= 0 else 2; r = gr[4] % nel if gr[4] >= 0 else 0
                o0 = rng32(seed, s, tick, 9_490_000 + tl) % KMAX     # remainder goes from a random start (no index bias)
                for kq in range(KMAX):
                    k = (kq + o0) % KMAX
                    if ts[0, tl, act, k] != 0 and elg[tl, act, k] > 0 and km[tl, k]:
                        g_ = q + (1 if r > 0 else 0); r -= 1 if r > 0 else 0
                        ts[1, tl, act, k] = min(ts[1, tl, act, k] + g_, gr[11])
                        if g_ > 0: ts[3, tl, act, k] += 1
                        if mode == 1: ts[1, tl, act, k] = max(ts[1, tl, act, k] - 2, 0)   # COIN: erase costs them 2
        hb = ((tsc[0] << 1) | (1 if mode == 1 else 0)) & 1023; tsc[0] = hb
        if mode == 1:
            tsc[2] += 1; pc = 0
            for b in range(10): pc += (hb >> b) & 1
            if gr[9] != 0 and pc >= 3: tsc[1] = 20     # L6 injury: sprouting x4 for 20 episodes
        tsc[5] += 1; upk = gr.shape[0] <= 12 or gr[12] <= 1 or tsc[5] % gr[12] == 0   # gr[12]: upkeep paid every gr[12] episodes
        if gr.shape[0] > 13 and gr[13] > 0 and tsc[5] % gr[13] == 0:   # L7 (Mac 12-11): slow lifelong turnover. A STABLE contact also pays 1 store
            for tl in range(M):                                          # every gr[13] episodes; trophic returns from use refill it; an unused one dies.
                for j in range(NO):
                    for k in range(KMAX):
                        if ts[0, tl, j, k] != 0 and ts[2, tl, j, k] != 0:
                            ts[1, tl, j, k] -= 1
                            if ts[1, tl, j, k] <= 0:
                                ts[0, tl, j, k] = 0; ts[1, tl, j, k] = 0; ts[2, tl, j, k] = 0; ts[3, tl, j, k] = 0; lock[tl, j, k] = 0; tsc[4] += 1
        for tl in range(M):
            if tact.shape[0] >= 2 and tact[tl] == 0 or not upk: continue
            for j in range(NO):                        # L2 upkeep, L4 prune, L5 stabilise (after gr[7] returns)
                for k in range(KMAX):
                    if ts[0, tl, j, k] != 0 and ts[2, tl, j, k] == 0:
                        ts[1, tl, j, k] -= gr[3]
                        if ts[1, tl, j, k] <= 0:
                            ts[0, tl, j, k] = 0; ts[1, tl, j, k] = 0; ts[3, tl, j, k] = 0; lock[tl, j, k] = 0; tsc[4] += 1
                        elif gr[8] != 0 and ts[3, tl, j, k] >= gr[7]: ts[2, tl, j, k] = 1
            kk = gr[1] * (4 if tsc[1] > 0 else 1)      # L1 sprout at dead sites (4 tries per candidate)
            for qq in range(kk):
                for tr in range(4):
                    ix = rng32(seed, s, tick, 9_500_000 + 1000 * tl + 16 * qq + tr) % (NO * KMAX); j = ix // KMAX; k = ix % KMAX
                    if ts[0, tl, j, k] == 0:
                        ts[0, tl, j, k] = 1; ts[1, tl, j, k] = gr[2]; ts[2, tl, j, k] = 0; ts[3, tl, j, k] = 0; w[tl, j, k] = gr[10]; lock[tl, j, k] = 0; tsc[3] += 1
                        break
        if tsc[1] > 0: tsc[1] -= 1
    out[0], out[1], out[2] = act, mode, tie

@njit(cache=True)
def probe(s, seed, G, TH, PH, LUT, N, cue, bg, role, Wc, w, U, E, sc, src, Wp, buf, scm, pres_out, base_tick, nrep, M, P, D, res):
    """cleared probe (s0c cleared=1): transient state cleared; learned w, wiring, dth stay. Frozen. res[ctx] += chose pres_out."""
    out = np.zeros(3, np.int64); st = np.zeros(7, np.int64)
    for ctx in range(2):
        for rep in range(nrep):
            U2 = U.copy(); E2 = E.copy() * 0; sc2 = sc.copy(); buf2 = buf * 0; scm2 = scm * 0
            for tl in range(M):
                for k in range(KMAX): U2[tl, 0, k] = 0; U2[tl, 2, k] = 0; U2[tl, 3, k] = 0; U2[tl, 4, k] = 0; U2[tl, 5, k] = 0
            for i in range(9): sc2[i] = 0
            sc2[9] = base_tick + ctx * 100_000 + rep * 1000
            episode(s, seed, G, TH, PH, LUT, N, 0 * cue + cue, bg, role, Wc, w, U2, E2, sc2, src, Wp, buf2, scm2, ctx, pres_out, 0, 1, 0, M, P, D, 0, 0, st, out)
            if out[0] == pres_out: res[ctx] += 1
            res[2 + ctx] += out[2]

if __name__ == '__main__' and sys.argv[1:2] == ['selftest']:      # M=1, P=0, no gate == s0c_body, 40 trials + probe, 4 worlds
    G, TH, PH, LUT = Q.load(os.path.join(HERE, '..', '..', 'CELL_EVO', 'MAC_EXCHANGE', 'genome.npz')); TH = TH.copy(); TH[7] = 0
    cue, bg, N, seed = Q.Q32(.3), Q.Q32(.02), 25, 78_100_051; ok = True
    for s in range(4):
        role, Wc, w, U, E, sc = Q.birth(s, seed, G, N); pres = s % 2; o1 = np.zeros(18, np.int64); dwo = np.zeros((2, 5), np.int64); kcp = np.zeros(KMAX, np.int64)
        r2, Wc2, w2, U2, E2, sc2, src, Wp, buf, scm = birth(s, seed, G, N, 1, 0, 0, 1, 0); o2 = np.zeros(3, np.int64); st = np.zeros(7, np.int64)
        A, B = [], []
        for tr in range(40):
            ctx = Q.rng32(seed, s, sc[9] + 1, 8_000_000) % 2
            Q.episode(s, seed, G, TH, PH, LUT, N, cue, bg, role, Wc, w, U, E, sc, ctx, pres, -1, 0, 1, 0, kcp, o1, 60, 35, 31, 0, dwo, 0, 1)
            episode(s, seed, G, TH, PH, LUT, N, cue, bg, r2, Wc2, w2, U2, E2, sc2, src, Wp, buf, scm, ctx, pres, 1, 0, 0, 1, 0, 1, 0, 0, st, o2)
            A.append(o1[0]); B.append(o2[0])
        ra = np.zeros(4, np.int64); rb = np.zeros(4, np.int64)
        Q.probe(s, seed, G, TH, PH, LUT, N, cue, bg, role, Wc, w, U, E, sc, pres, 1, 50_000_000, 5, ra)
        probe(s, seed, G, TH, PH, LUT, N, cue, bg, r2, Wc2, w2, U2, E2, sc2, src, Wp, buf, scm, pres, 50_000_000, 5, 1, 0, 1, rb)
        same = A == B and np.array_equal(w, w2[0]) and np.array_equal(ra, rb) and np.array_equal(U, U2[0]); ok &= same
        print('world', s, 'EXACT' if same else 'DIFF', ra, rb)
    print('SELFTEST', 'PASS' if ok else 'FAIL')
