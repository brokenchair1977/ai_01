# TIS body (Mac 12-11): LIVING TISSUE laws L1-L6 (eli2/ipad/growth/LIVING_TISSUE_GRID.md, frozen) on a COPY of iPad dcr_body.py.
# gr[0]=0 (default) -> bit-exact to dcr_body (tis_check.py runs dcr_check + dcr5_check with this body substituted).
# gr = [on, k_sp, s0, upkeep u, pool P (-1 = infinite: +2 each), L3 (1 PRES | 2 COIN), stab store th, stab episodes, L5 on, L6 on, w0 sprout, store cap]
# ts[0] live, ts[1] store, ts[2] stable, ts[3] consecutive episodes with store >= th, per (output j, cell k): the contact table.
# gr[12] (optional) stabilise mode: 0 = store >= th held gr[7] consecutive episodes | 1 = gr[7] trophic RETURNS received in total (tag-and-capture count)
# gr[13] (optional) eligibility: 0 = elg (pre AND output spiked, t<25) | 1 = pre cell spiked in t<25 onto the CHOSEN output (the target that acted)
# tsc = [erase history bits (last 10 world episodes), L6 timer, erases, sprouts, prunes, -, -, -]
# Readout and route (a) see LIVE contacts only. Laws run at episode end (not in probes). All integer, counter rng.
# DCR v0 body (iPad session 12-11): a COPY of Mac STAY0c s0c_body.py (commit 4df4596) with three additions, all OFF by default
# (bit-exact to s0c_body at X=0, gmode<=3: checked by dcr_check.py):
#  X = [rst, gl] (Q16): the RG cell law from eli2/ipad/neuron (N4 input-reset of h, N5a plateau-gated eligibility xb + gl*h, learning only).
#  gmode 4 = YOKED random: per-episode budget ybd[0] of ACTUAL nonzero w changes (from the activity arm, deficit carried by the runner).
#    Gate opens on random ticks with p = min(1, 1.5 * need / (ticks_left * r_est)), r_est = recency-weighted updates per open tick (halved each episode by the runner);
#    a hard cap inside the contact loop makes the count never exceed the budget. ybd = [need, upd_sum, open_ticks].
#  gmode 5 (rung 2a, absolute floor): open if layer fraction > pool avg AND > gq (Q16, a genome constant).
#  gmode 6 (rung 2b, afferent): open if this tick's excitatory input drive utot > its own running average gst[0] (decay gq, Q16).
#  gmode 7 (rung 2b, Mac form): open if the number of input-line spikes this tick >= gq.
#  mem = [mode, p1, p2] (DCR rung 3, memory keeping in the CONTACT; MEMORY_KEEPING_DERIVATION.md):
#    mode 1 M1 LATCH: every p1-th plastic tick each output w moves 1 LSB toward the nearer of two levels w0/2, 3w0/2 (mid w0). Not counted
#    as a learning update (contact physics, same for a yoked twin). mode 2 M2 CASCADE: visible change dlt >> depth; depth (0..p2) +1 after
#    p1 same-direction actual changes, -1 after p1 opposite ones (direction flips at depth 0). ms = [depth, run, direction] per contact.
#  gst = [afferent running avg, layer-fraction sum, tick count, -]; diagnostics never change dynamics.
#  dly=1 (DCR delay episode, chat 14 / Mac edit): bg on ALL lines, no ctx cue, NO consequence window (no preserve/erase, no zero-input
#    t25-34, no action used). gcnt[2] counts actual nonzero w changes (as s0c); gcnt[0] open ticks. No food or reward anywhere (as s0c). Live ELI untouched: this is a copy.
# STAY0c THRUM body (Mac 12-10): s0_body + a content-free plasticity GATE from outside the body (Queen/genome rhythm).
# gmode 0 none | 1 rhythm (tick % gP) < gD | 2 random, P(open) = gq | 3 activity: open when this tick's layer fraction > recent pool avg.
# gcnt[2] counts actual (non-zero) weight changes. The gate carries timing only; it never reads context, action, consequence or any score. gcnt[0] += open ticks while plastic.
# STAY0a body (Mac, 12-10) = EQ3 body (commit b709405) + 2 switches, both bit-exact OFF at skipq=0, homeo=1:
#  skipq (Q32): brownout. Each tick, layer unit k is NOT RUN with probability skipq (counter rng 7_100_000+k): no update of v/h/dth,
#  no spike, no plasticity on its output weights. The same rule for every arm (finite budget, no reward).
#  homeo=0: threshold homeostasis frozen (dth unchanged); the repair-disabled control uses homeo=0 with plast=0.
# ELI2 EQ3 mechanism body (Mac, 12-10): eq_body.py from EQ2 (commit da43e9b) plus four switches that are OFF at their base values
# (Tn=60, pstart=35, winmask=31, ez=0) -> bit-exact to EQ2 (checked by `eq3_run.py eq2check` = EQ2 smoke hash).
#  Tn: episode length; pstart: perturbation start (15 ticks); winmask: plasticity only in windows whose bit is set
#  (0 decision t<25 | 1 consequence 25..34 | 2 gap 35..pstart-1 | 3 perturbation pstart..pstart+14 | 4 rest); ez: eligibility E zeroed at t=25.
#  dwo[j, win] accumulates the applied weight change of output j per window (logging only); out[8..17] = E sum chosen/unchosen at t=pstart (pre-delivery),
#  output spikes chosen/unchosen t>=25, output drive chosen/unchosen t>=25,
#  output trace ybar chosen/unchosen at t=pstart, FRESH output spikes chosen/unchosen in 35..pstart-1 (logging only).
# ---- EQ2 header follows ----
# ELI2 equal-cost test body (12-10). A COPY: the live ELI process, its state and the shared kernel are untouched.
# Same cell law and genome as eli2_body.py E0, with four changes for this test only:
#  - no food and no reward anywhere: the kernel reads none (the food-gated law terms are zero by construction);
#  - two symmetric output cells (same law, separate weights/traces); EQ2: the action = whichever receives more summed drive in t 0..24
#    (EQ1 used spike counts: 60-90% ties because without food the output cells rarely fire; tie: coin);
#  - consequence at t=25, same immediate work for either action (600 cell-state writes, no input t 25..34):
#      PRESERVE writes each cell's transient state back unchanged; ERASE writes h, v, xbar, last-spike to 0. Weights, claws and
#      the threshold history dth are never touched. (Input bursts were tried first and could NOT erase the stored context:
#      CALIBRATION_NOTES.md.) Later work differs (erase ~2.7% fewer events t25-59): logged per trial, no budget in this test;
#  - context cue t 0..14 (one of two 8-line sets), optional perturbation t 35..49 (9 P-lines), rest to t 59.
# Integer Q16, counter rng, bit-exact like E0.
import numpy as np
from numba import njit
import sys, os
sys.path; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from eli2_body import rng32, m16, clamp, load, Q32

KMAX, T = 600, 60

@njit(cache=True)
def birth(s, seed, G, N):
    fan, finh, ginh, w0 = G[11], G[12], G[14], G[8]
    key = np.empty(N, np.int64)
    for n in range(N): key[n] = rng32(seed, s, 0, 2_000_000 + n)
    role = np.empty(N, np.int64); o = np.argsort(key, kind='mergesort')
    for r in range(N): role[o[r]] = r                   # role 0-7 context 1, 8-15 context 2, 16-24 perturbation lines (index-permuted per world)
    Wc = np.zeros((KMAX, N), np.int64); ck = np.empty(N, np.int64)
    for k in range(KMAX):
        for n in range(N): ck[n] = rng32(seed, s, 0, 5_000_000 + k * N + n)
        oo = np.argsort(ck, kind='mergesort')
        for r in range(N):
            if r < fan: Wc[k, oo[r]] = 65536
            elif r < fan + finh: Wc[k, oo[r]] = -ginh
    w = np.empty((2, KMAX), np.int64)
    for j in range(2):
        for k in range(KMAX): w[j, k] = m16(w0, 32768 + (rng32(seed, s, 0, 4_000_000 + 1000 * j + k) >> 16))
    U = np.zeros((6, KMAX), np.int64)                   # v, dth, h, sp, spl, xbar
    E = np.zeros((2, KMAX), np.int64)                   # eligibility per output
    sc = np.zeros(12, np.int64)                         # vo0 vo1 ao0 ao1 yb0 yb1 c0 c1 apl tick events touched
    return role, Wc, w, U, E, sc

@njit(cache=True)
def episode(s, seed, G, TH, PH, LUT, N, cue, bg, role, Wc, w, U, E, sc, ctx, pres_out, cons_in, pert, plast, short, kcp, out,
            Tn, pstart, winmask, ez, dwo, skipq, homeo, gmode=0, gP=1, gD=1, gq=0, gcnt=np.zeros(3, np.int64), X=np.zeros(2, np.int64), ybd=np.zeros(3, np.int64), dly=0, gst=np.zeros(4, np.int64), mem=np.zeros(3, np.int64), ms=np.zeros((3, 2, 600), np.int64), tf=np.zeros(4, np.int64), wsl=np.zeros((2, 600), np.int64), lkb=np.zeros((2, 600), np.int64), elp=np.zeros((2, 600), np.int64), gr=np.zeros(12, np.int64), ts=np.zeros((4, 2, 600), np.int64), tsc=np.zeros(8, np.int64)):
    """one episode. cons_in: -1 = consequence follows own action; 0 preserve / 1 erase = forced (yoked / calibration).
    short=1: probe (t 0..24 only, no consequence). out: [action, mode, cnt0, cnt1, hpre, hpost, events_25_59, tie]"""
    av, aa, ba, ax, ay, ac, ae = G[0], G[1], G[2], G[3], G[4], G[5], G[6]
    K, thr, akc, hk, gapl = G[10], G[13], G[15], G[16], G[17]
    gpl, ap, kih, gti, eta = G[18], G[19], G[20], G[21], G[22]
    NT = KMAX // 10
    rst, gl = X[0], X[1]
    v, dth, h, sp, spl, xbar = U[0], U[1], U[2], U[3], U[4], U[5]
    apl, tick, events, touched = sc[8], sc[9], sc[10], sc[11]
    x = np.zeros(N, np.int64); u = np.zeros(KMAX, np.int64); ti = np.zeros(NT, np.int64)
    cnt = np.zeros(2, np.int64); drv = np.zeros(2, np.int64); spo = np.zeros(2, np.int64)
    act, mode, hpre, hpost, ev2, tie = -1, -1, 0, 0, 0, 0
    TT = 25 if short else Tn
    elg = np.zeros((2, KMAX), np.int64); dsj = np.zeros(2, np.int64); tfS = tf[0]
    fsm = tf[4] if tf.shape[0] > 5 else 0; fsp = tf[5] if tf.shape[0] > 5 else 0
    rcn = tf[8] if tf.shape[0] > 8 else 0; pak = np.zeros(KMAX, np.int64)   # RECONSOLIDATION: reactivated locked contacts go labile at an erase
    etd = tf[10] if tf.shape[0] > 10 else 0                # ELIGIBILITY TRACE across episodes: elg starts as etd (Q16) x last episode's elg
    if etd != 0 and short == 0:
        for j in range(2):
            for k in range(KMAX): elg[j, k] = (elp[j, k] * etd) >> 16
    cnj = tf[11] if tf.shape[0] > 11 else 0                # CONJUNCTION SENSE (12-11): 1 -> one 6-line block per (temp ctx x RPM band) state,
                                                           # lines 6c..6c+5, c = 2 ctx + sn2 - 1 (needs sn2 1|2); 0 = separate senses (old, bit-exact)
    sn2 = tf[9] if tf.shape[0] > 9 else 0                  # SECOND SENSE (machine): 1 -> lines 16-19, 2 -> lines 20-23, during t<15
    pnn = tf[7] if tf.shape[0] > 7 else 0                  # PNN lock: 0 off, -1 permanent, N > 0 leaks after N episodes with no erase write
    pk_ = np.zeros(KMAX, np.int64); sk_ = np.zeros(KMAX, np.int64); e35 = np.zeros(2, np.int64); yb35 = np.zeros(2, np.int64); fr = np.zeros(2, np.int64); so2 = np.zeros(2, np.int64); dr2 = np.zeros(2, np.int64)
    for t in range(TT):
        tick += 1
        wi = 0 if t < 25 else (1 if t < 35 else (2 if t < pstart else (3 if t < pstart + 15 else 4)))
        pw = plast and ((winmask >> wi) & 1)
        if t == 25 and dly == 0:
            for k in range(KMAX): hpre += h[k]
            if act < 0:
                if drv[0] > drv[1]: act = 0
                elif drv[1] > drv[0]: act = 1
                else:
                    act = 1 if rng32(seed, s, tick, 7_000_000) < 2147483648 else 0; tie = 1
            mode = cons_in if cons_in >= 0 else (0 if act == pres_out else 1)
            for k in range(KMAX):                            # consequence at t=25: the world writes every cell's transient state.
                if mode == 1:                                # ERASE: plateau h, potential v, trace xbar, last spike set to 0
                    h[k] = 0; v[k] = 0; xbar[k] = 0; spl[k] = 0
                else:                                        # PRESERVE: the same 600 writes, each writing the value already there
                    h[k] = h[k]; v[k] = v[k]; xbar[k] = xbar[k]; spl[k] = spl[k]
            if mode == 1 and fsm != 0 and tf.shape[0] > 6 and tf[6] != 0:   # LOCK-IN at an erase (all contacts): 1 RESET w_fast to 0;
                for j2 in range(2):                                          # 2 CONSOLIDATE: w_slow takes the whole weight, w_fast = 0
                    for k in range(KMAX):
                        if tf[6] == 1: w[j2, k] = wsl[j2, k]
                        else: wsl[j2, k] = w[j2, k]
            if mode == 1 and pnn != 0 and rcn != 0:          # retrieval + surprise: an erase unlocks every locked contact whose cell was
                for j2 in range(2):                          # active in t<25 (reactivated); route (a) below rewrites and relocks the chosen ones
                    for k in range(KMAX):
                        if pak[k] != 0: lkb[j2, k] = 0
            if mode == 1 and tfS > 0:                        # ROUTE (a) (Mac pure_body): a physical erase depresses the chosen output's
                for k in range(KMAX):                        # contacts by tfS x pre-post coincidences (ticks t<25 where cell k AND it spiked)
                    if elg[act, k] > 0 and (gr[0] == 0 or ts[0, act, k] != 0):
                        if pnn != 0: lkb[act, k] = 1                 # PNN: the erase write locks this contact (fresh)
                        if fsm != 0:                         # FAST/SLOW split: route (a) writes the SLOW weight only; fast part kept
                            fk = w[act, k] - wsl[act, k]; wsl[act, k] = clamp(wsl[act, k] - tfS * elg[act, k], 0, 65536)
                            w[act, k] = clamp(wsl[act, k] + fk, 0, 65536)
                        else: w[act, k] = clamp(w[act, k] - tfS * elg[act, k], 0, 65536)
            touched += KMAX
            if ez:
                for k in range(KMAX): E[0, k] = 0; E[1, k] = 0
        if t == pstart:
            for k in range(KMAX): e35[0] += E[0, k]; e35[1] += E[1, k]
            yb35[0] = sc[4]; yb35[1] = sc[5]
        if t == 35:
            for k in range(KMAX): hpost += h[k]
        e0 = events
        nin = np.int64(0)
        for n in range(N):
            rl = role[n]
            if 25 <= t < 35 and dly == 0:                                 # consequence: exactly 50 input spikes either way, no background
                x[n] = 0                                         # consequence window: NO input for either action
            else:
                rate = bg
                if cnj == 0:
                    if dly == 0 and t < 15 and ((ctx == 0 and rl < 8) or (ctx == 1 and 8 <= rl < 16)): rate += cue
                    if dly == 0 and t < 15 and sn2 != 0 and ((sn2 == 1 and 16 <= rl < 20) or (sn2 == 2 and 20 <= rl < 24)): rate += cue
                elif dly == 0 and t < 15 and 6 * (2 * ctx + sn2 - 1) <= rl < 6 * (2 * ctx + sn2): rate += cue   # CONJUNCTION code
                if dly == 0 and pert and pstart <= t < pstart + 15 and rl >= 16: rate += cue
                x[n] = 1 if rng32(seed, s, tick, n) < rate else 0
            events += x[n]; nin += x[n]
        for k in range(KMAX):
            acc = np.int64(0)
            for n in range(N):
                if x[n]: acc += Wc[k, n]
            u[k] = acc
        utot = np.int64(0)
        for k in range(KMAX):
            if u[k] > 0: utot += u[k]                                 # afferent drive this tick (excitatory input only)
        touched += KMAX * N
        nsl = np.int64(0)
        for k in range(KMAX): nsl += spl[k]
        apl = m16(32768, apl) + (nsl << 16) // K
        for tt in range(NT):
            a_ = np.int64(0)
            for j in range(10): a_ += spl[tt * 10 + j]
            ti[tt] = (a_ << 16) // 10
        nsp = np.int64(0)
        for k in range(KMAX):
            if skipq > 0 and rng32(seed, s, tick, 7_100_000 + k) < skipq:
                sk_[k] = 1; sp[k] = 0; continue
            sk_[k] = 0
            tk = ti[k // 10]
            vk = m16(akc, v[k]) + u[k] - m16(gapl, apl) + m16(thr, m16(gpl, h[k]) - m16(gti, tk))
            f_ = 1 if (k < K and vk > thr + dth[k]) else 0
            if f_: vk = 0
            v[k] = vk; sp[k] = f_; nsp += f_
            hk_ = h[k]
            if rst != 0 and u[k] > 0: hk_ = hk_ - m16(rst, hk_)          # RG: own claws see input -> plateau lets go
            h[k] = clamp(m16(ap, hk_) + 65536 * f_ - m16(kih, apl + tk), 0, 65536)
            if homeo: dth[k] = clamp(dth[k] + m16(hk, f_ * 65536 - 2621), -m16(58982, thr), 20 * 65536)
            if pstart <= t < pstart + 15 and f_: kcp[k] += 1
        events += nsp
        gop = 1
        if gmode == 1: gop = 1 if ((tick + gq) % gP) < gD else 0        # gq = phase offset for the rhythm
        elif gmode == 2: gop = 1 if rng32(seed, s, tick, 7_200_000) < gq else 0
        elif gmode == 3: gop = 1 if ((nsp << 16) // K) > apl else 0
        elif gmode == 5: gop = 1 if (((nsp << 16) // K) > apl and ((nsp << 16) // K) > gq) else 0     # DCR rung 2a: ABSOLUTE floor gq (Q16 layer fraction)
        elif gmode == 6:                                                                           # DCR rung 2b: AFFERENT gate, gq = avg decay (Q16)
            gop = 1 if utot > gst[0] else 0
        elif gmode == 7: gop = 1 if nin >= gq else 0                                                 # rung 2b (Mac form): >= gq input spikes this tick
        elif gmode == 4:
            gop = 0
            if pw != 0 and ybd[0] > 0:
                r_est = (ybd[1] // ybd[2]) if ybd[2] > 0 else 200
                if r_est < 1: r_est = 1
                den = (TT - t) * r_est
                num = (3 * ybd[0]) // 2
                gop = 1 if num >= den else (1 if rng32(seed, s, tick, 7_300_000) < (num << 32) // den else 0)
        if gmode == 6:
            gst[0] = m16(gq, gst[0]) + m16(65536 - gq, utot)          # update AFTER the gate decision
        gst[1] += (nsp << 16) // K; gst[2] += 1                                                   # diagnostic: layer-fraction sum, ticks (no effect)
        u0 = gcnt[2]
        if pw: gcnt[0] += gop; gcnt[1] += 1
        for j in range(2):
            uo = np.int64(0)
            for k in range(KMAX):
                if sp[k] and (gr[0] == 0 or ts[0, j, k] != 0): uo += w[j, k]
            idx = uo >> 8
            fo = LUT[idx] if idx <= 16383 else LUT[16383] + m16(G[9], uo - (16383 << 8))
            if tf[1] != 0: fo += tf[2 + j]                    # ROUTE (b): the output unit's own slow excitability state
            vo = m16(av, sc[j]) + fo
            s_ = 1 if vo > 65536 + sc[2 + j] else 0
            if s_: vo = 0
            sc[j] = vo; sc[2 + j] = m16(aa, sc[2 + j]) + m16(ba, s_ * 65536); spo[j] = s_
            events += s_
            if t < 25 and s_ and tfS > 0:
                for k in range(KMAX):
                    if sp[k]: elg[j, k] += 1
            if t < 25: cnt[j] += s_; drv[j] += fo
            else: so2[j] += s_; dr2[j] += fo
            if 35 <= t < pstart: fr[j] += s_
        for j in range(2):
            so = 65536 * spo[j]
            sc[4 + j] = m16(ay, sc[4 + j]) + so
            sc[6 + j] = m16(ac, sc[6 + j]) + (65536 - ac) * spo[j]
        for k in range(KMAX):
            if sk_[k]: continue
            xk = 65536 * sp[k]
            xb = m16(ax, xbar[k]) + xk; xbar[k] = xb
            if gl != 0: xb = xb + m16(gl, h[k])                     # RG: a held unit stays eligible (learning only)
            for j in range(2):
                so = 65536 * spo[j]; yb = sc[4 + j]; cc = sc[6 + j]
                ek = m16(ae, E[j, k]) + m16(PH[0], m16(xb, so)) + m16(PH[1], m16(xk, yb)) + m16(PH[2], m16(xb, yb)) + m16(PH[3], xk)
                ek = clamp(ek, -655360, 655360); E[j, k] = ek
                if pw and gop and not (pnn != 0 and lkb[j, k] > 0):     # a PNN-locked contact ignores fast plasticity
                    wk = w[j, k]
                    dw = (m16(TH[0], m16(xb, so)) + m16(TH[1], m16(xk, yb)) + m16(TH[2], m16(xb, yb)) + m16(TH[3], xk)
                          + m16(TH[4], xb) + m16(TH[5], so) + m16(TH[6], yb) + m16(TH[7], wk)
                          + m16(TH[8], m16(xb, cc)) + m16(TH[9], m16(m16(xb, cc), cc)) + m16(TH[15], ek))   # food terms 10-14: food = 0
                    prod = eta * dw; dlt = prod >> 32
                    if (prod & 0xFFFFFFFF) > rng32(seed, s, tick, 1_000_000 + 100_000 * j + k): dlt += 1
                    if mem[0] == 2:                                           # M2 CASCADE: visible change scaled by 2^-depth
                        dd = ms[0, j, k]
                        dlt = (dlt >> dd) if dlt >= 0 else -((-dlt) >> dd)
                    nw = clamp(wk + dlt, 0, 65536)
                    if gmode == 4 and nw != wk:
                        if ybd[0] <= 0: nw = wk                            # hard cap: never exceed the yoked budget
                        else: ybd[0] -= 1
                    dwo[j, wi] += nw - wk; w[j, k] = nw; dsj[j] += nw - wk
                    if nw != wk: gcnt[2] += 1                     # ACTUAL weight updates (Codex: match update counts)
                    if mem[0] == 2 and nw != wk:                          # depth grows on K same-direction changes, falls on K opposite
                        sg = 1 if nw > wk else -1
                        if ms[2, j, k] == 0: ms[2, j, k] = sg
                        if sg == ms[2, j, k]:
                            ms[1, j, k] = (ms[1, j, k] if ms[1, j, k] > 0 else 0) + 1
                            if ms[1, j, k] >= mem[1]:
                                if ms[0, j, k] < mem[2]: ms[0, j, k] += 1
                                ms[1, j, k] = 0
                        else:
                            ms[1, j, k] = (ms[1, j, k] if ms[1, j, k] < 0 else 0) - 1
                            if ms[1, j, k] <= -mem[1]:
                                if ms[0, j, k] > 0: ms[0, j, k] -= 1
                                else: ms[2, j, k] = sg
                                ms[1, j, k] = 0
        if mem[0] == 1 and pw != 0 and (tick % mem[1]) == 0:           # M1 LATCH: contact physics, every plastic tick, gate-independent
            wlo = G[8] >> 1; whi = G[8] + (G[8] >> 1)
            for j in range(2):
                for k in range(KMAX):
                    wk = w[j, k]
                    if wk > whi or (wk < G[8] and wk > wlo): w[j, k] = wk - 1     # above hi, or in the lower basin: toward the nearer level
                    elif wk < wlo or (wk >= G[8] and wk < whi): w[j, k] = wk + 1
        if gmode == 4 and pw != 0 and gop != 0: ybd[1] += gcnt[2] - u0; ybd[2] += 1
        touched += KMAX
        for k in range(KMAX): spl[k] = sp[k]
        if t < 25:
            for k in range(KMAX): pk_[k] += sp[k]
        if rcn != 0 and t < 25:
            for k in range(KMAX):
                if sp[k]: pak[k] = 1
        if t >= 25: ev2 += events - e0
    if short and act < 0:
        if drv[0] > drv[1]: act = 0
        elif drv[1] > drv[0]: act = 1
        else:
            act = 1 if rng32(seed, s, tick, 7_000_000) < 2147483648 else 0; tie = 1
    if tf[1] != 0 and plast != 0:                          # ROUTE (b): per-output slow state integrates its own contacts' net learned change
        for j in range(2):                                 # (population sum, one number per output unit), gain 2^-(tf[1]-1); never decays
            sh = tf[1] - 1
            b_ = tf[2 + j] + ((dsj[j] >> sh) if dsj[j] >= 0 else -((-dsj[j]) >> sh))
            tf[2 + j] = clamp(b_, -1048576, 1048576)
    if etd != 0 and short == 0:
        for j in range(2):
            for k in range(KMAX): elp[j, k] = elg[j, k]
    if pnn > 0 and short == 0:                             # PNN leak: unlock after pnn episodes with no new erase write
        for j in range(2):
            for k in range(KMAX):
                if lkb[j, k] > 0:
                    lkb[j, k] += 1
                    if lkb[j, k] > pnn: lkb[j, k] = 0
    if fsm != 0 and short == 0:                            # w = w_slow + w_fast. 1: fast part decays each episode by Q16 factor fsp
        for j in range(2):                                 # (half-life set by the runner); 2: fast part bounded to +-fsp of w_slow
            for k in range(KMAX):
                fk = w[j, k] - wsl[j, k]
                fk = m16(fsp, fk) if fsm == 1 else clamp(fk, -fsp, fsp)
                w[j, k] = clamp(wsl[j, k] + fk, 0, 65536)
    if gr[0] != 0 and short == 0:                          # ---- LIVING TISSUE laws (episode end) ----
        if dly == 0 and act >= 0:
            el = np.zeros((2, KMAX), np.int64); nel = 0
            for j in range(2):                             # L3 eligibility: live contact whose pre AND post spiked together (t<25)
                for k in range(KMAX):
                    em = gr.shape[0] > 13 and gr[13] == 1
                    if ts[0, j, k] != 0 and ((pk_[k] > 0 and j == act) if em else elg[j, k] > 0) and (gr[5] == 2 or (mode == 0 and j == act)):
                        el[j, k] = 1; nel += 1
            if nel > 0:                                    # L3 trophic return: a fixed pool split among the eligible (competition)
                q = gr[4] // nel if gr[4] >= 0 else 2; r = gr[4] % nel if gr[4] >= 0 else 0
                for j in range(2):
                    for k in range(KMAX):
                        if el[j, k]:
                            g_ = q + (1 if r > 0 else 0); r -= 1 if r > 0 else 0
                            ts[1, j, k] = min(ts[1, j, k] + g_, gr[11])
                            if gr.shape[0] > 12 and gr[12] == 1 and g_ > 0: ts[3, j, k] += 1
            if gr[5] == 2 and mode == 1:                   # COIN: an erase costs the chosen output's coincident contacts 2 store
                for k in range(KMAX):
                    if ts[0, act, k] != 0 and ((pk_[k] > 0) if (gr.shape[0] > 13 and gr[13] == 1) else elg[act, k] > 0): ts[1, act, k] = max(ts[1, act, k] - 2, 0)
            hb = ((tsc[0] << 1) | (1 if mode == 1 else 0)) & 1023; tsc[0] = hb
            if mode == 1:
                tsc[2] += 1
                pc = 0
                for b in range(10): pc += (hb >> b) & 1
                if gr[9] != 0 and pc >= 3: tsc[1] = 20       # L6 injury: local sprouting x4 for 20 episodes
        for j in range(2):                                 # L2 upkeep, L4 prune, L5 stabilize
            for k in range(KMAX):
                if ts[0, j, k] != 0 and ts[2, j, k] == 0:
                    ts[1, j, k] -= gr[3]
                    if ts[1, j, k] <= 0:
                        ts[0, j, k] = 0; ts[1, j, k] = 0; ts[3, j, k] = 0; tsc[4] += 1
                    elif gr[8] != 0:
                        if not (gr.shape[0] > 12 and gr[12] == 1): ts[3, j, k] = ts[3, j, k] + 1 if ts[1, j, k] >= gr[6] else 0
                        if ts[3, j, k] >= gr[7]: ts[2, j, k] = 1
        kk = gr[1] * (4 if tsc[1] > 0 else 1)          # L1 sprout at counter-rng DEAD sites (4 tries per candidate)
        for qq in range(kk):
            for tr in range(4):
                ix = rng32(seed, s, tick, 9_500_000 + 16 * qq + tr) % (2 * KMAX); j = ix // KMAX; k = ix % KMAX
                if ts[0, j, k] == 0:
                    ts[0, j, k] = 1; ts[1, j, k] = gr[2]; ts[2, j, k] = 0; ts[3, j, k] = 0; w[j, k] = gr[10]; tsc[3] += 1
                    break
        if tsc[1] > 0: tsc[1] -= 1
    sc[8], sc[9], sc[10], sc[11] = apl, tick, events, touched
    out[0], out[1], out[2], out[3], out[4], out[5], out[6], out[7] = act, mode, cnt[0], cnt[1], hpre, hpost, ev2, tie
    if act >= 0:
        out[8], out[9], out[10], out[11], out[12], out[13] = e35[act], e35[1 - act], so2[act], so2[1 - act], dr2[act], dr2[1 - act]
        out[14], out[15], out[16], out[17] = yb35[act], yb35[1 - act], fr[act], fr[1 - act]

@njit(cache=True)
def probe(s, seed, G, TH, PH, LUT, N, cue, bg, role, Wc, w, U, E, sc, pres_out, cleared, base_tick, nrep, res, X=np.zeros(2, np.int64), tf=np.zeros(4, np.int64), gr=np.zeros(12, np.int64), ts=np.zeros((4, 2, 600), np.int64)):
    """independent frozen-learning free-choice probes from a snapshot (current transient state, or cleared transient state).
    cleared: 0 = current state; 1 = transient state cleared (v, h, sp, spl, xbar, E, output/pool scalars); 2 = also dth reset
    (only learned weights and wiring remain). Each probe trial restarts from the same snapshot at a fixed tick (identical inputs
    for every condition). res[ctx] = # choosing pres_out, res[2+ctx] = # ties."""
    kcp = np.zeros(KMAX, np.int64); out = np.zeros(18, np.int64); dwo = np.zeros((2, 5), np.int64)
    for ctx in range(2):
        for rep in range(nrep):
            U2 = U.copy(); E2 = E.copy(); sc2 = sc.copy(); w2 = w.copy()
            if cleared:
                for k in range(KMAX):
                    if cleared == 2: U2[1, k] = 0
                    U2[0, k] = 0; U2[2, k] = 0; U2[3, k] = 0; U2[4, k] = 0; U2[5, k] = 0; E2[0, k] = 0; E2[1, k] = 0
                for i in range(9): sc2[i] = 0
            sc2[9] = base_tick + ctx * 100_000 + rep * 1000
            episode(s, seed, G, TH, PH, LUT, N, cue, bg, role, Wc, w2, U2, E2, sc2, ctx, pres_out, 0, 0, 0, 1, kcp, out, 25, 35, 31, 0, dwo, 0, 1, 0, 1, 1, 0, np.zeros(3, np.int64), X, np.zeros(3, np.int64), 0, np.zeros(4, np.int64), np.zeros(3, np.int64), np.zeros((3, 2, 600), np.int64), tf, np.zeros((2, 600), np.int64), np.zeros((2, 600), np.int64), np.zeros((2, 600), np.int64), gr, ts.copy(), np.zeros(8, np.int64))
            if out[0] == pres_out: res[ctx] += 1
            res[2 + ctx] += out[7]
