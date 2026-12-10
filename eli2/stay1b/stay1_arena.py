# STAY1b arena (Mac 12-10) = STAY1 arena + P[16] ECON bits: 1 = RAM rent per SLOT (charged at KMAX whatever K), 2 = body size K fixed
# (daughter inherits the parent's K exactly; other genes mutate as before). STAY1 found 'shrink and sit' (K -> 10, rent ~16 < grant ~268).
# STAY1 arena kernel (Mac, 12-10, DRAFT for calibration; frozen later with the protocol). Copies only; no food, no reward, no score.
# A finite arena of NS slots. Each living body is an E0 cell body (eli2_body.py law, integer Q16, counter rng) whose genome is ONE int64
# vector GEN (G[0..24] incl. RG genes 23/24, TH[0..15], PH[0..3], coupling genes). It lives on a TICK BANK:
#   running one tick costs C_RUN*K/600 milli-ticks; each output spike costs C_SPIKE; each sweep the arena grants Q milli-ticks split
#   equally among living bodies. RENT: holding K units in RAM costs C_MEM*K/600 milli-ticks every sweep, run or not. A body is run only if
#   bank >= its tick cost. Bank below 0 (debt) for Z consecutive sweeps -> dies, its slot is RELEASED. (v0.2 12-10: without rent, equal
#   sharing meant an empty bank refilled every sweep and starvation could never kill; arena froze full.)
# The only place the body can sense its bank: the old food slots of the law (TH[10..14]) and the output drive (wus) now read
#   gi * gain and gd * gain, where gain = 65536 on a tick when ticks flowed into the bank. gi = gd = 0 -> the law is blind to its bank.
# gk (commit): at each trial end, if the trial brought no gain, only (1-gk) of that trial's weight change is kept. gk = 0 -> all kept.
# COPY: when bank >= cthr and a slot is free (or the reaper frees one), the body writes its genome bytes + K*BPU bytes into it at
#   cfrac*BMAX bytes per sweep, paying COST_BYTE per byte from its own bank. Copy errors: each genome byte gets one bit flip with prob MU.
#   The daughter is BUILT by birth() from the copied genome (new development: her own wiring), with nbank milli-ticks from the parent.
# WORLD (per body, its own clock): 40-tick trials. FLOW arm: cue A or B on lines t0-9; after the cue that currently "means flow", ticks
#   flow into the bank during t15-24, but only on ticks when the body's output fires (FLOW per spike, at most FCAP per trial). The
#   meaning flips every R trials (per-body rng). NOWORLD arm (0): background input only, no flow. PASSIVE arm (2): same cues and window,
#   flow on coin-flip ticks instead of the body's own spikes (income not contingent on acting). EARNED:GRANT split sets Q and FCAP (protocol).
import numpy as np
from numba import njit, prange
import sys, os
_H = os.path.dirname(os.path.abspath(__file__))
_R = os.path.join(_H, '..') if os.path.exists(os.path.join(_H, '..', 'genome.npz')) else os.path.join(_H, '..', 'ai_01_push', 'eli2')
sys.path.insert(0, _R)                                              # repo layout: eli2/stay1 -> eli2; dev layout: ../ai_01_push/eli2
from eli2_body import rng32, m16, clamp

KMAX, N, TT = 600, 25, 40
NGG, NTH, NPH = 25, 16, 4
I_TH, I_PH = NGG, NGG + NTH
I_GI, I_GD, I_GK, I_CTHR, I_CFRAC, I_NBANK = 45, 46, 47, 48, 49, 50
NGEN = 51

@njit(cache=True)
def build(bid, seed, GEN, Wc, w, lines):
    """birth(): wiring and lines from the body's own id (development), weights from its genome. In place."""
    fan = clamp(GEN[11], 0, N); finh = clamp(GEN[12], 0, N - fan); ginh = GEN[14]; w0 = GEN[8]
    key = np.empty(N, np.int64)
    for n in range(N): key[n] = rng32(seed, bid, 0, 2_000_000 + n)
    o = np.argsort(key, kind='mergesort')
    for n in range(N): lines[n] = 0
    for r in range(N):
        if r < 10: lines[o[r]] = 1
        elif r < 20: lines[o[r]] = 2
    ck = np.empty(N, np.int64)
    for k in range(KMAX):
        for n in range(N): ck[n] = rng32(seed, bid, 0, 5_000_000 + k * N + n)
        oo = np.argsort(ck, kind='mergesort')
        for r in range(N):
            Wc[k, oo[r]] = 65536 if r < fan else (-ginh if r < fan + finh else 0)
    for k in range(KMAX): w[k] = clamp(m16(w0, 32768 + (rng32(seed, bid, 0, 4_000_000 + k) >> 16)), 0, 65536)

@njit(cache=True)
def tick(bid, seed, GEN, LUT, Wc, w, wtr, U, sc, lines, world, bg, cue, FLOW, FCAP, R, C_RUN, C_SPIKE, plast, W0, W1):
    """one world tick for one body. sc: vo ao ybar c apl tick trial ftr(flow this trial) fedcue gaintr bank spent.
    Returns milli-ticks spent (the caller has checked bank > 0)."""
    G = GEN; TH = GEN[I_TH:I_TH + NTH]; PH = GEN[I_PH:I_PH + NPH]
    av, aa, ba, ax, ay, ac, ae, wus, bsl = G[0], G[1], G[2], G[3], G[4], G[5], G[6], G[7], G[9]
    K, thr, akc, hk, gapl = clamp(G[10], 10, KMAX), G[13], G[15], G[16], G[17]
    gpl, ap, kih, gti, eta = G[18], G[19], G[20], G[21], G[22]
    gi, gd, gk = G[I_GI], G[I_GD], G[I_GK]
    v, dth, h, sp, spl, xbar, e = U[0], U[1], U[2], U[3], U[4], U[5], U[6]
    vo, ao, ybar, c, apl, tk_, trial, ftr, fedcue, gaintr = sc[0], sc[1], sc[2], sc[3], sc[4], sc[5], sc[6], sc[7], sc[8], sc[9]
    t = tk_ % TT
    if t == 0:                                                     # trial start: commit rule for the trial that just ended, new trial
        if tk_ > 0 and gk != 0 and gaintr == 0:
            for k in range(KMAX): w[k] = wtr[k] + m16(65536 - gk, w[k] - wtr[k])
        for k in range(KMAX): wtr[k] = w[k]
        trial += 1; ftr = 0; gaintr = 0
        if trial % R == 0: fedcue = rng32(seed, bid, trial, 3_100_000) & 1
    tk_ += 1
    ty = rng32(seed, bid, tk_ - t, 3_000_000) & 1                    # this trial's cue (drawn from the trial's first tick)
    x = np.zeros(N, np.int64); u = np.zeros(KMAX, np.int64); ti = np.zeros(KMAX // 10, np.int64)
    for n in range(N):
        rate = bg
        if world and t < 10 and lines[n] == ty + 1: rate += cue
        x[n] = 1 if rng32(seed, bid, tk_, n) < rate else 0
    for k in range(KMAX):
        acc = np.int64(0)
        for n in range(N):
            if x[n]: acc += Wc[k, n]
        u[k] = acc
    nsl = np.int64(0)
    for k in range(KMAX): nsl += spl[k]
    apl = m16(32768, apl) + (nsl << 16) // K
    for tt in range(KMAX // 10):
        a_ = np.int64(0)
        for j in range(10): a_ += spl[tt * 10 + j]
        ti[tt] = (a_ << 16) // 10
    for k in range(KMAX):
        tk = ti[k // 10]
        vk = m16(akc, v[k]) + u[k] - m16(gapl, apl) + m16(thr, m16(gpl, h[k]) - m16(gti, tk))
        f_ = 1 if (k < K and vk > thr + dth[k]) else 0
        if f_: vk = 0
        v[k] = vk; sp[k] = f_
        hk_ = h[k]
        if G[23] != 0 and u[k] > 0: hk_ = hk_ - m16(G[23], hk_)       # RG input-reset (iPad N4)
        h[k] = clamp(m16(ap, hk_) + 65536 * f_ - m16(kih, apl + tk), 0, 65536)
        dth[k] = clamp(dth[k] + m16(hk, f_ * 65536 - 2621), -m16(58982, thr), 20 * 65536)
    uo = np.int64(0)
    for k in range(KMAX):
        if sp[k]: uo += w[k]
    idx = clamp(uo >> 8, 0, 1 << 30)
    fo = LUT[idx] if idx <= 16383 else LUT[16383] + m16(bsl, uo - (16383 << 8))
    gain = 65536 if sc[11] > 0 else 0                              # last tick's inflow, sensed this tick (sc[11] = inflow flag)
    vo = m16(av, vo) + fo + m16(gd, gain)
    spo = 1 if vo > 65536 + ao else 0
    if spo: vo = 0
    ao = m16(aa, ao) + m16(ba, spo * 65536)
    inflow = 0
    act = spo if world == 1 else (1 if (world == 2 and rng32(seed, bid, tk_, 3_200_000) < 2147483648) else 0)   # 2 = coin PASSIVE; 3 = YOKED (act 0)
    if world and act and ty == fedcue and W0 <= t < W1 and ftr < FCAP:
        inflow = FLOW if ftr + FLOW <= FCAP else FCAP - ftr
        ftr += inflow; gaintr += inflow
    food = m16(gi, gain)                                           # interoception: the law's old food slots read the sensed gain
    ybar = m16(ay, ybar) + 65536 * spo
    c = m16(ac, c) + (65536 - ac) * spo
    for k in range(KMAX):
        xk = 65536 * sp[k]
        xb = m16(ax, xbar[k]) + xk; xbar[k] = xb
        if G[24] != 0: xb = xb + m16(G[24], h[k])                  # RG learning gate (iPad N5)
        so = 65536 * spo
        ek = m16(ae, e[k]) + m16(PH[0], m16(xb, so)) + m16(PH[1], m16(xk, ybar)) + m16(PH[2], m16(xb, ybar)) + m16(PH[3], xk)
        ek = clamp(ek, -655360, 655360); e[k] = ek
        if plast:
            wk = w[k]
            dw = (m16(TH[0], m16(xb, so)) + m16(TH[1], m16(xk, ybar)) + m16(TH[2], m16(xb, ybar)) + m16(TH[3], xk)
                  + m16(TH[4], xb) + m16(TH[5], so) + m16(TH[6], ybar) + m16(TH[7], wk)
                  + m16(TH[8], m16(xb, c)) + m16(TH[9], m16(m16(xb, c), c)) + m16(TH[10], m16(food, ek))
                  + m16(TH[11], m16(food, xb)) + m16(TH[12], m16(food, ybar)) + m16(TH[13], food)
                  + m16(TH[14], m16(food, wk)) + m16(TH[15], ek))
            prod = eta * dw
            dlt = prod >> 32
            if (prod & 0xFFFFFFFF) > rng32(seed, bid, tk_, 1_000_000 + k): dlt += 1
            w[k] = clamp(wk + dlt, 0, 65536)
    for k in range(KMAX): spl[k] = sp[k]
    sc[0], sc[1], sc[2], sc[3], sc[4], sc[5], sc[6], sc[7], sc[8], sc[9] = vo, ao, ybar, c, apl, tk_, trial, ftr, fedcue, gaintr
    sc[11] = inflow
    spent = (C_RUN * K) // KMAX + C_SPIKE * spo
    return spent, inflow, spo

@njit(cache=True)
def mutate(seed, cid, src, dst, MU, FL):
    for i in range(NGEN):
        g = np.int64(src[i])
        for j in range(4):                                          # the 4 bytes of the stored int32 gene
            if rng32(seed, cid, 0, 9_000_000 + 8 * i + 2 * j) < MU:
                bit = 8 * j + (rng32(seed, cid, 0, 9_000_000 + 8 * i + 2 * j + 1) & 7)
                FL[i, bit] += 1                                  # flip-position log (mutational bias vs selection)
                g32 = np.int64(np.int32(g & 0xFFFFFFFF)) ^ (np.int64(1) << bit)
                g = np.int64(np.int32(g32 & 0xFFFFFFFF))
        dst[i] = g

@njit(parallel=True, cache=True)
def run(seed, NS, sweeps, GEN0, nseed, LUT, P, world, plast_mask, reaper, log_every, LOG, GLOG, YS, YI, YA, ymode, FL, snap_every, SNAPG, SNAPA):
    """P: Q, C_RUN, C_SPIKE, Z, BMAX, COST_BYTE, BPU, MU, FLOW, FCAP, R, bg, cue, C_MEM, W0, W1 (ints; bg/cue Q32; flow window W0 <= t < W1 in the 40-tick trial).
    GEN0: (n_seed_genomes, NGEN) seed genomes; nseed bodies are placed in slots 0..nseed-1 round-robin.
    reaper: 0 released-only, 1 oldest-first (FIFO), 2 random slot. plast_mask: 1 = plasticity on (0 = lineage plasticity-off control).
    YOKE (EQ2-style): ymode 1 = record every inflow event (sweep, slot, amount) into YS/YI/YA; ymode 2 = replay them (world 3):
    the yoked body in that slot at that sweep receives and senses the income, whoever it is; income to an empty slot is lost.
    Returns also the number of yoke events, yoked income LOST (slot empty) and DELIVERED (to whatever body holds the slot index).
    snap_every > 0: genomes and alive mask of every slot are copied into SNAPG/SNAPA at sweeps snap_every, 2*snap_every, ..."""
    Q, C_RUN, C_SPIKE, Z, BMAX, COST_BYTE, BPU, MU, FLOW, FCAP, R, bg, cue, C_MEM, W0, W1 = P[0], P[1], P[2], P[3], P[4], P[5], P[6], P[7], P[8], P[9], P[10], P[11], P[12], P[13], P[14], P[15]
    ECON = P[16]
    GEN = np.zeros((NS, NGEN), np.int64); Wc = np.zeros((NS, KMAX, N), np.int64); w = np.zeros((NS, KMAX), np.int64)
    wtr = np.zeros((NS, KMAX), np.int64); U = np.zeros((NS, 7, KMAX), np.int64); SC = np.zeros((NS, 12), np.int64)
    lines = np.zeros((NS, N), np.int64)
    alive = np.zeros(NS, np.int64); bank = np.zeros(NS, np.int64); starve = np.zeros(NS, np.int64); bid = np.zeros(NS, np.int64)
    born = np.zeros(NS, np.int64); lineage = np.zeros(NS, np.int64)
    cp_to = np.full(NS, -1, np.int64); cp_prog = np.zeros(NS, np.int64); reserved = np.zeros(NS, np.int64)
    spent = np.zeros(NS, np.int64); inflow = np.zeros(NS, np.int64)
    nextid = 1
    for i in range(nseed):
        GEN[i] = GEN0[i % GEN0.shape[0]]; bid[i] = nextid; nextid += 1; lineage[i] = i % GEN0.shape[0]
        build(bid[i], seed, GEN[i], Wc[i], w[i], lines[i]); alive[i] = 1; bank[i] = GEN[i, I_NBANK]
    births = 0; deaths = 0; li = 0; yn = 0; yp = 0; ycap = YS.shape[0]; ylost = 0; ydeliv = 0; si = 0
    for sw in range(sweeps):
        nl = 0
        for i in range(NS): nl += alive[i]
        if nl == 0: break
        g = Q // nl
        for i in range(NS):
            if alive[i]: bank[i] += g
        for i in prange(NS):                                        # bodies are independent within a sweep
            spent[i] = 0; inflow[i] = 0
            if alive[i] and bank[i] >= (C_RUN * clamp(GEN[i, 10], 10, KMAX)) // KMAX + C_SPIKE:
                sp_, inf_, _ = tick(bid[i], seed, GEN[i], LUT, Wc[i], w[i], wtr[i], U[i], SC[i], lines[i], world, bg, cue, FLOW, FCAP, R,
                                    C_RUN, C_SPIKE, plast_mask, W0, W1)
                spent[i] = sp_; inflow[i] = inf_
        if ymode == 1:
            for i in range(NS):
                if inflow[i] > 0 and yn < ycap: YS[yn] = sw; YI[yn] = i; YA[yn] = inflow[i]; yn += 1
        elif ymode == 2:
            while yp < YS.shape[0] and YS[yp] < sw: yp += 1
            while yp < YS.shape[0] and YS[yp] == sw:
                j = YI[yp]
                if alive[j]: inflow[j] += YA[yp]; SC[j, 11] = YA[yp]; SC[j, 9] += YA[yp]; ydeliv += YA[yp]
                else: ylost += YA[yp]                               # slot empty in YOKED: income lost, LOGGED
                yp += 1
        for i in range(NS):                                         # bookkeeping, slot order (deterministic)
            if not alive[i]: continue
            bank[i] += inflow[i] - spent[i] - (C_MEM * (KMAX if (ECON & 1) else clamp(GEN[i, 10], 10, KMAX))) // KMAX
            if bank[i] >= 0: starve[i] = 0
            else: starve[i] += 1
            if starve[i] >= Z:                                      # death by starvation: slot released (and any copy in progress lost)
                alive[i] = 0; deaths += 1
                if cp_to[i] >= 0: reserved[cp_to[i]] = 0; cp_to[i] = -1
                continue
            if cp_to[i] < 0 and bank[i] >= GEN[i, I_CTHR]:          # start a copy: find a slot
                tgt = -1
                for j in range(NS):
                    if not alive[j] and not reserved[j]: tgt = j; break
                if tgt < 0 and reaper == 1:                         # FIFO: evict the oldest living body that is not this one
                    best = -1
                    for j in range(NS):
                        if alive[j] and j != i and not reserved[j] and (best < 0 or born[j] < born[best]): best = j
                    tgt = best
                elif tgt < 0 and reaper == 2:
                    j = rng32(seed, 77, sw, 9_900_000 + i) % NS
                    if alive[j] and j != i and not reserved[j]: tgt = j
                if tgt >= 0:
                    if alive[tgt]: alive[tgt] = 0; deaths += 1
                    reserved[tgt] = 1; cp_to[i] = tgt; cp_prog[i] = 0
            if cp_to[i] >= 0:                                       # copying: bytes written this sweep, paid from the bank
                nb = m16(clamp(GEN[i, I_CFRAC], 0, 65536), BMAX)
                if nb > 0 and bank[i] >= nb * COST_BYTE:
                    bank[i] -= nb * COST_BYTE; cp_prog[i] += nb
                size = 4 * NGEN + clamp(GEN[i, 10], 10, KMAX) * BPU
                if cp_prog[i] >= size:
                    j = cp_to[i]; mutate(seed, nextid, GEN[i], GEN[j], MU, FL)
                    if ECON & 2: GEN[j, 10] = GEN[i, 10]
                    bid[j] = nextid; nextid += 1
                    for k in range(KMAX): U[j, 0, k] = 0; U[j, 1, k] = 0; U[j, 2, k] = 0; U[j, 3, k] = 0; U[j, 4, k] = 0; U[j, 5, k] = 0; U[j, 6, k] = 0
                    for q in range(12): SC[j, q] = 0
                    build(bid[j], seed, GEN[j], Wc[j], w[j], lines[j])
                    nbk = clamp(GEN[i, I_NBANK], 0, bank[i]); bank[i] -= nbk; bank[j] = nbk
                    alive[j] = 1; starve[j] = 0; born[j] = sw; lineage[j] = lineage[i]; reserved[j] = 0; cp_to[i] = -1; births += 1
        if snap_every > 0 and (sw + 1) % snap_every == 0 and si < SNAPG.shape[0]:
            for i in range(NS):
                SNAPA[si, i] = alive[i]
                for q in range(NGEN): SNAPG[si, i, q] = GEN[i, q]
            si += 1
        if sw % log_every == 0 and li < LOG.shape[0]:
            nl = 0; bs = 0; ins = 0
            for i in range(NS):
                if alive[i]: nl += 1; bs += bank[i]; ins += inflow[i]
            LOG[li, 0] = sw; LOG[li, 1] = nl; LOG[li, 2] = births; LOG[li, 3] = deaths; LOG[li, 4] = bs; LOG[li, 5] = ins
            for q in range(NGEN):
                acc = np.int64(0)
                for i in range(NS):
                    if alive[i]: acc += GEN[i, q]
                GLOG[li, q] = acc // max(nl, 1)
            for q in range(2):                                      # lineage share (seed genome 0 vs 1)
                acc = 0
                for i in range(NS):
                    if alive[i] and lineage[i] == q: acc += 1
                LOG[li, 6 + q] = acc
            li += 1
    return GEN, alive, bank, bid, lineage, w, yn, ylost, ydeliv, births, deaths
