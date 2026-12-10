# ELI2 kernel spec v0.1 (E0 port). Shared by Aster (x86) and the Mac (ARM). Both ports must be bit-exact.

**E0 goal:** run the reference body (R2_wide + plateau g1 a.95 k1.5, no organ, no push) as an integer machine body. Judge it on the frozen holdout v1 + base battery at S≥256 fresh seeds: every NEG/POS within ±.05 of the float body.

## 1. Bytes (all integers; "Q8" means value × 256)
**Genome blob** (`genome.eli2`, little-endian; the ONLY thing a body reads its law from, and copied inside the body):
- header: magic "ELI2", version u16, n_bytes u32
- cell law (output cell): `av, aa, ax, ay, ac, ae` as u16 Q16 decay multipliers; `ba, wus, w0` u16 Q8; `eta` u32 Q32
- `th[16]`, `ph[4]`: i32 Q16
- dendrite: a 16384-entry i32 LUT `F[u]`, u in Q8 from 0..16383 (0..64; the output drive is never negative), giving f(u) in Q16. Above 64, f = F[16383] + b·(u − 16383). **The LUT is computed ONCE on Aster in float64, rounded, and stored.** Ports never recompute exp or sigmoid, so the machines can't disagree.
- layer: `K u16, fan u8, finh u8, thr u16 Q8, ginh u16 Q8, akc u16 Q16, hk u16 Q16 (Q16 of the per-spike nudge), gapl u16 Q8`
- plateau: `gpl u16 Q8, ap u16 Q16, kih u16 Q8`, tile inhibition `gti u16 Q8`, TILE=10 (loops off: wrec=0)
- an evolvable spare region (zeros) for E1 growth genes

**v0.1 precision rule:** at E0 every state is i32 Q16 (1.0 = 65536). Only the WEIGHTS are u8 with stochastic rounding (the proven Q8 result). Squeezing states to Q8 comes at E1, row by row, each with a holdout check.
**Unit (layer cell), 16 bytes:** `v i32 Q16 | dth i32 Q16 | h i32 Q16 (0..65536) | sp u8 | pad 3`
**Output cell:** `v, a, ybar, c` i32 Q16
**Contact (layer→output), 12 bytes:** `w u8 (0..255 = 0..1) | pad 3 | xbar i32 Q16 | e i32 Q16 (clamp ±10)`
**Claws (input→layer):** CSR fan-out list per input line: `ptr[N+1] u32, idx[] u16, sign[] i8` (+1 exc, −1 inh; inhibitory strength = ginh)

## 2. One tick (fixed order; every port does exactly this)
Notation: `mulQ16(a,b) = (a*b) >> 16` with arithmetic shift (floor), int64 intermediate. All clamps are saturating.
1. **Input:** x[n] = 1 if `rng(seed, tile, tick, n) < rate_n` (rate in Q32). Rates come from the world.
2. **Layer drive:** for each n with x[n]=1, for each claw q: `u[idx] += (sign>0 ? 256 : −ginh)`.
3. **APL (global pool, from LAST tick's spikes):** `apl = (apl >> 1) + (nsp_last << 8) / K` (Q8).
4. **Tile pool:** `ti[t] = (Σ sp_last in tile t << 8) / 10` (Q8).
5. **Each layer cell k < K, in index order:**
   - `v = mulQ16(akc, v) + u[k] − mulQ8(gapl, apl) + mulQ8(thr, mulQ8(gpl, h) − mulQ8(gti, ti))`
   - `sp = v > thr + dth`; if sp then v = 0
   - `h = clamp(mulQ16(ap, h) + 256·sp − mulQ8(kih, apl + ti), 0, 255)`
   - `dth = clamp(dth + hk_step·(sp ? +24 : −1), −0.9·thr, 20·256)`. The firing set-point .04 = 1/25, so +24/−1 is the integer form; hk_step comes from hk.
6. **Output cell:**
   - `uo = Σ_k sp_k · w_k` (Q8); `uo = F[clamp(uo, −512, 511)]` (dendrite LUT)
   - `v = mulQ16(av, v) + uo + wus·food`; `spo = v > 256 + a`; if spo then v = 0; `a = mulQ16(aa, a) + ba·spo`
7. **Traces + learning (every contact, dense at E0):**
   - `xbar = mulQ16(ax, xbar) + 256·sp_k`; `ybar = mulQ16(ay, ybar) + 256·spo`; `c = mulQ16(ac, c) + (65536 − ac)·spo`
   - `e` and `dw` exactly as cellevo.Cells.step (16 terms; m = food), in Q16 int64
   - `Δw = eta · dw` in Q32, then **stochastic rounding** to u8 steps with `rng(seed, tile, tick, 1_000_000 + k)`; clamp 0..255
8. **Energy ledger (counted in-program, starts at E0):** `events += nsp + spo + Σ x`, `bytes_touched += claws touched + contacts updated`. Logged per trial. Nothing in the body reads it yet: no food, no reward.

**RNG:** `rng(seed, tile, tick, i) = splitmix64(seed ^ (tile<<48) ^ (tick<<20) ^ i)`, top 32 bits. Identical on every machine.

## 3. World (E0 = the float world's statistics, NOT its random numbers)
- Trials of 50 ticks: cue for t<20 at rate bg+cue on the cue's lines, bg = .02; food on ticks 15..22 for food trials.
- A, B = random halves of the 20 lines per world; trial types A, B, A+B; NEG worlds reward A and B, POS worlds reward A+B.
- The holdout v1 conditions as in Mac holdout.py (sha256 14c4eb0a…).
- Score = spikes before food per trial type, same pass rule (d ≥ 1).

## 4. E0 deliverables
- `eli2_body.py` (numba @njit, single thread) + `genome_build.py` (float genome → genome.eli2: Aster only, file shared).
- **Bit-exact check:** both ports run world seed 1 for 10 trials and print the sha256 of the full state after every trial. The two lists must match.
- **Function check:** holdout v1 + base at S=256 within ±.05 of the float reference.
- **Speed:** ticks/s and events/s per byte of body, on RAM/CPU. (VRAM comes at E1.)

Known limit: the output law is dense in time (xbar decays every tick), so step 7 touches all K contacts per tick. E1 replaces it with lazy closed-form catch-up on events.

## 5. v0.2 SETTLEMENT (Mac questions A-J, 12-09). Overrides everything above where they differ.
- **A/E (all states):** E0 = float-faithful. EVERY state is i32 Q16 (1.0 = 65536), weights included: w i32 Q16, clamp 0..65536. Squeezing to u8/Q8 is an E1 experiment, row by row.
- **C (rounding):** `mulR16(a,b) = (a*b + 32768) >> 16`, int64, arithmetic shift, for both signs. Decays reach 0.
- **B (dth):** `dth = clamp(dth + mulR16(hk, sp*65536 − 2621), −mulR16(58982, thr), 20*65536)`. 2621 = round(.04·65536), 58982 = round(.9·65536).
- **D:** e i32 Q16, clamp ±655360.
- **F (dw):** operands Q16 in int64. Products are pairwise mulR16 left to right, in the order written in cellevo TERMS (e.g. `xbar*c*c` = mulR16(mulR16(xbar,c),c)); `m*e` = mulR16(m,e). Each term then mulR16(th_i, term); dw = Σ in int64 (Q16). e likewise with ph.
- **Δw:** `prod = eta_Q32 * dw` (int64). `w += prod >> 32` (floor), plus 1 if `(prod & 0xFFFFFFFF) > rng32(...)`: stochastic rounding of the remainder, valid for both signs. Clamp 0..65536.
- **G:** eta < 1 at E0 (Q32). Marked as an E0-only limit.
- **H (RNG + world):** tile = world index s. The tick counter is global per world from birth (never reset per trial). The world draws everything from the same rng:
  - `i = n` (0..N−1): input line n at that tick, `x = rng32 < round(rate·2^32)`.
  - `i = 1_000_000 + k`: Δw rounding for contact k.
  - At birth (tick 0): `i = 2_000_000 + n` line-order key (A = lines ranked 0..9, B = 10..19, decoy = 20..24, stable sort by key); `i = 4_000_000 + k`: w init = mulR16(w0, 32768 + (rng32 >> 16)); `i = 5_000_000 + k*N + n`: claw rank key (per cell, lines sorted by key: the first fan are excitatory, the next finh inhibitory).
  - At each trial's first tick: `i = 3_000_000` trial type (rng32 % 3); `3_000_001` decoy coin (< 2^31); `3_000_002` burst coin; `3_000_003` burst start (rng32 % max(us−10,1)).
  - Worlds with even s are NEG, odd s are POS.
- **I (dendrite LUT):** `uo = Σ_k sp_k·w_k` (Q16). `F` indexed by `uo >> 8`, clamped 0..16383; F values Q16. Above the table: `F[16383] + mulR16(b, uo − (16383<<8))`. No interpolation.
- **J (pools):**
  - `apl = mulR16(32768, apl) + (nsp_last << 16) / K` (floor), K = alive count from the genome.
  - `ti = (Σ sp_last in tile << 16) / 10`. Tiles = consecutive blocks of 10 over KMAX = 600 (dead cells never fire).
- **Layer v (Q16):** `v = mulR16(akc,v) + u − mulR16(gapl,apl) + mulR16(thr, mulR16(gpl,h) − mulR16(gti,ti))`; u = Σ claws (exc +65536, inh −ginh).
- **Output:** `v = mulR16(av,v) + F(uo) + wus·food`; spike if `v > 65536 + a`.
- **Float reference** (Aster, S=256, holdout v1 seeds 91M, battery seeds 92M), NEG/POS:

| Test | NEG/POS |
|---|---|
| holdout gap45 | .133/.539 |
| holdout cue10 | .156/.758 |
| holdout decoy | .656/.875 |
| holdout burst | 1.0/.953 |
| holdout cue10_dec | .195/.688 |
| battery base | 1.0/.977 |
| battery wk_jit | .992/.719 |
| battery wk_dis | .594/.891 |
| battery jit_swp | .992/.922 |
| battery dis_swp | .992/1.0 |
| battery combo | .578/.922 |
| battery assoc | 1.0 |

  Plasticity off: 0 NEG everywhere. File: ELI2_MACHINE/ref_float_scores.json; genome: ref_genome.npy.

## 6. v0.3 readings (Mac's independent port, 12-09). Both ports give the same hash under these rules.
- (a) Birth is tick 0; every trial starts with tick += 1, and every later tick in the trial also adds 1.
- (b) Claws, contacts and learning run over all KMAX=600 cells; only cells k<K can fire.
- (c) Input rates are summed in integer Q32 (bg + cue + decoy .3 + burst .23).
- (d) The battery base trial is T=50; holdout trials are us+20.
- genome_build note: the decode runs in float32 with half-even rounding (comment fixed). The genome blob is the authority; a float64 rebuild would differ by 1 LSB in TH[14] and in 2212 LUT entries.
**E0 STATUS: PASS on both machines.** x86 = ARM bit-exact (hash 2f40f71c…c6bb5). Two independent ports give the same hash, and the S=1024 holdout rows are identical.
