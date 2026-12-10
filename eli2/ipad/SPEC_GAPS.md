# ELI2 kernel spec v0.3: gaps and findings from the third port (iPad session, 12-10)

The numpy port (`eli2_body_np.py`) matches the E0 hash `2f40f71c…c6bb5` and is identical to the numba body on every
condition (6 conditions × 8 worlds × 90 trials, plasticity on and off). Its tick kernel is written from the spec and vectorized
over all 600 cells. The items below are **not** in spec v0.3 and had to be read from `eli2_body.py`. Propose adding them as §7 of v0.4.

## A. The world/trial (the spec defines the kernel, not the world)
1. `us = 20 + gap` if gap > 0, else 15. `T = T_fixed` if given (base = 50), else `us + 20`.
2. Food (and m) = 65536 for `us <= t < us + 8` on rewarded trials. Reward: NEG world (even s) feeds A and B; POS world (odd s) feeds A+B.
3. Response = output spikes for `t < us` (the spec says "before food", which is the same thing only once `us` is defined).
4. Cue on `t < 20` at rate bg + cue. Decoy: lines of rank ≥ 20 (N=25 only) get +.3 = 1288490189 Q32 for `20 <= t < 30`. Burst: all lines get +.23 = 987842478 Q32 for `b0 <= t < b0 + 10`.
5. Line-order key: `i = 2_000_000 + epoch*1000 + n` (the spec omits `epoch*1000`; epoch 0 = E0, used by E2's reshuffles).
6. Holdout conditions table (N, cue, gap, decoy, burst, T_fixed): gap45 (25,.3,45,0,0,0), cue10 (25,.1,0,0,0,0), decoy (25,.15,0,1,0,0), burst (25,.3,0,0,1,0), cue10_dec (25,.1,0,1,0,0), base (20,.3,0,0,0,50). Seeds 93_000_000 + 104729·i.

## B. Kernel details stated only in v0.1 form (v0.2 §5 should restate them in Q16)
7. Plateau `h`: Q16, clamp 0..65536, `+65536·sp` (v0.1 text says 0..255, +256).
8. `wus·food` and `ba·spo` are mulR16 products of Q16 values; `c += (65536 − ac)·spo` is a plain product (no rounding).
9. The output's ybar and c are updated in step 7 BEFORE e and dw, and e/dw use the NEW xbar/ybar/c. The contact's "x" in TERMS is the layer spike (65536·sp_k), "s" is the output spike.
10. `uo >= 0` always (weights ≥ 0), so the LUT clamp is only on the top: `idx = uo >> 8`; above 16383, linear tail with `bsl` = G[9].
11. Genome G order (23 ints): av aa ba ax ay ac ae wus w0 bsl | K fan finh thr ginh akc hk gapl | gpl ap kih gti eta. (The v0.1 header order differs.)
12. Hash = sha256(resp int64[ntr] ‖ types int64[ntr] ‖ w int64[600]), world seed 1, s = 1, N = 25, cue .3, bg .02, holdout timing (T=35), 10 trials.

## C. Finding: round-to-nearest does not make decays reach 0
v0.2 C says that with `mulR16` "decays reach 0". They don't. A decay `a` stalls in a symmetric dead band `|x| ≤ 0.5/(1−a)` LSB:
a = .9 → ±4 LSB; ap ≈ .999 → ±500 LSB (.0076). The v0.1 floor bug was one-sided (−1 stuck, so thresholds only rose). This band is
symmetric and tiny, so it biases nothing and no change is needed for E0. Reword it as "decays reach a ±0.5/(1−a) LSB band". It may
matter at E1 if states are squeezed to Q8: at Q8 the band is 256× larger relative to 1.0 (a = .999 → ±1.95).

## D. Speed of the numpy port (cloud x86, 4 cores, one world, plast on)
~3.7k ticks/s, ~93k events/s. Its purpose is to check the spec, not to be fast (numba: ~150-250k ticks/s per core).
