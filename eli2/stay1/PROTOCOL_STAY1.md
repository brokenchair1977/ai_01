# STAY1: the ELI copy arena (FROZEN v1.0 12-10 after chat 13's freeze check; was DRAFT v0.4, 12-10, Aster review points 1-5 added; v0.3 12-10 after STAY0a/0b/0b-v2, FOOD1 holdout and the host-limit audit; was v0.2, after the Codex audit, Mac, 12-10. To be frozen with code and analysis before any run; Aster replicates; Codex audits)
Question (Brian): what makes a body STAY a body? Life = copy + food + copy + food. We decide nothing. The only things we set are
that the machine is finite, and that copying and living cost real ticks. Copies only. No live ELI state is used. No reward
signal, and nothing reads a score.

## 0. Steps before the arena (Codex audit; each is frozen and run first)
- STAY0a ONE body, finite shared budget and lesion: does it repair or retain responsive organisation? Control: repair disabled
  (plasticity and homeostasis off after the lesion). Measured on frozen probes, as in alive (d).
- STAY0b daughter: rebuilt by birth() from the copied genome bytes, NOT loaded from a parent snapshot. Does the rebuilt body regain
  function by itself? Compared with a snapshot-loaded daughter (that is storage, not reproduction).
- Already shown (Codex, 16 EQ3 copies): moving tile groups with their wiring and weights together leaves all 1,024 probe vectors
  identical; moving the weights alone changes 416 choices. Function is the arrangement, not the bytes.
- RESULTS (both machines bit-exact): STAY0a: without a teacher, plasticity after damage drifts AWAY from the learned bias (lesion+brownout
  plastic .000 vs frozen .112, TH7_0); frozen keeps it. STAY0b v2 (256 worlds): rebuilt daughters regain the parent's LEVEL (same dev 1.00,
  new dev .90 of the parent's gain) but not its per-world specifics (corr ~0 with new wiring). Codex host-limit audit (fee22e95): 0/1467
  erased wiring rows return; genome-born daughter relearns .375->.708, adaptation-off .375->.388. So a copy must carry the GENOME; learned
  specifics are relearned, not inherited. FOOD1 holdout: raw energy teaches ~0; sensing the gain (SIGNAL) or gain-gated keeping (COMMIT) works.
- Informative null, kept: a lineage that copies fastest but loses function (as in GENESIS) is a result, not a failure.

## 1. The arena (the finite machine)
- NS slots in RAM. Each slot holds one body: genome bytes (int32 Q16 genes) + state. Arms: NS = 32, 128, and the e1_plan
  size for the machine (M5: body_units/600 ≈ 873; same rule on Aster from its own probe, so the arena size is machine-made).
- A sweep = one tick for every body that is run. Fixed update order (slot index), integer Q16, counter rng (splitmix64,
  reserved i-ranges below): bit-exact on Mac and Aster.
- CPU budget: each sweep the arena grants Q ticks in total, split equally among occupied slots (base metabolism). More bodies = less each.
- RAM RENT (v0.3): holding K units costs C_mem x K/600 every sweep, run or not (RAM = body mass). The grant is set so a FULL arena cannot
  pay everyone's rent (Q < NS x rent); otherwise starving bodies go dormant on the grant forever and the arena freezes (calibration v0.1/v0.3).
- EARNED:GRANT split e:g (chat 13): most income in the world arm should be EARNED by acting, the grant only a base. Otherwise the only
  selectable trait is spending less (shrinking wins in every arm). Calibration grid includes 0:1, 1:1, 3:1.
- LOGICAL vs REAL limits: the bank and rent are logical accounting inside the deterministic kernel; the body can sense them and they kill.
  Host ceilings (Aster cgroup CPUQuota/MemoryMax, Mac RLIMIT_CPU) are real but invisible to ELI (they change wall-clock only; Codex
  audit: identical JSON under a 50% CPU / 512 MiB cgroup). Neither is joules (section 11).

## 2. A body's tick bank (metabolism = real work, counted in-program)
- Running one tick costs C_run × K/600 from the body's own bank (K = active units, a gene). Each output spike costs C_spike.
- A body is run only if its bank covers one tick. Bank below 0 (debt, from rent) for Z consecutive sweeps -> slot freed (starvation).
- Copying: once the bank is above the copy threshold (gene), the body spends the copy fraction (gene) of its ticks writing its
  genome into a free slot. Cost = genome bytes + K × bytes per unit, at B bytes per tick, so a bigger body pays more to copy.
  The newborn is built from the copied bytes by birth() and starts with the bank its parent wrote into it (a gene).
- Copy errors: each of the 4 bytes of each stored int32 gene gets one random bit flip with probability mu (rng 9_000_000+). Real errors,
  no clipping except what birth()/the kernel already clamp. MUTATION SCALE (Aster point 2): kept as is (a): a high-bit or sign flip can
  move gi from 0 to +-huge in one step; that is real and the paired FLOW/YOKED rule handles it. AND (b) logged: per gene, the count of
  flips at each of the 32 bit positions (FL[gene, bit]), so selection can be told from mutational bias (the YOKED/NO-WORLD arms get
  the same flip process; a gene that rises in FLOW only, against a flip log that is the same across arms, is selection).
- Space (finite RAM): eviction is itself a selection rule (oldest-first favours fast copying; Codex). PRIMARY: a copy can only go into a
  RELEASED slot (one freed by starvation); no eviction. Comparison arms: oldest-first (Tierra FIFO) and an index-neutral random slot.

## 3. Two worlds
- NO-WORLD arm: inputs are background only (bg .02). Ticks come only from the shared grant.
- FLOW arm (Aster's design): E2-like cue trials on 25 lines. A cue predicts a flow window. During the flow, ticks flow into the
  bank ONLY on ticks when the body's output fires. Cue meanings are reshuffled every R trials, so learning can pay but is never forced.
  Total flow per trial is capped (FCAP, from the split).
- FLOW WINDOW (12-10, agreed with chat 13 before any test run): flow during the cue, t0-9 (PRIMARY). Why: calibration v0.4 showed the
  seeds fire ~95% of their output spikes in t0-9 and almost none in t15-24; the late window was unreachable (0-1 births in FLOW while a
  coin arm turned over). This is a world-reachability fix decided on disjoint calibration seeds by viability only, not outcome tuning.
  WHAT t0-9 TESTS: DISCRIMINATION (fire for the fed cue, not for the unfed one; meanings reshuffled every R trials). It does NOT test
  prediction across a delay; no claim of prediction is made from STAY1. The delayed-flow window (t15-24) is kept as a REPORTED SECONDARY
  arm ('seeds cannot reach it' is a finding) and is the next rung once a lineage persists.
- If neither window is viable at any grant level in the calibration grid, that is reported to Brian and the grid is not widened silently.
- PASSIVE controls (same cues, same window, same cap, income NOT contingent on acting): (a) YOKED, the primary control: replays the paired
  FLOW run's exact inflow series (sweep, slot, amount) into the same slots, as the EQ2 yoke; income matched exactly, only contingency
  differs (verified: recording leaves FLOW bit-identical; replay delivers the same inflow). (b) coin at a fixed rate (calibration only).
  PRIMARY CONTRAST: FLOW vs YOKED at the same split, seed and window. YOKED(seed i) replays the inflow recorded by FLOW(seed i+1, cyclic):
  income from a DIFFERENT copy. (A self-yoke is a perfect clone - same genome, rng and inputs -> same spikes -> same income -> identical to
  FLOW; the v1.0 smoke showed it, so it was replaced before freezing.) Replayed inflow goes to whatever body holds that slot index; if the
  slot is empty it is LOST and logged (yoke_lost, yoke_delivered), so income matching is reported, not assumed (smoke: 2.3% lost).

## 4. Heritable coupling genes (all may evolve to 0; logged by lineage; THIS is the answer to Brian's food question)
- gi interoception gain (SIGN, Aster point 3): gi multiplies ONLY the gain part: a flag = 65536 on the tick after ticks flowed INTO the bank
  (earned or yoked inflow), else 0. Losses (rent, spikes, copying) are NOT sensed in this version. food = gi x flag enters the old food
  slots TH[10..14]. gi is signed and may go negative (a law that unlearns on gain is also a finding). gi = 0: blind to its bank.
- gd drive gain: bank inflow powers output firing (as wus/ENERGY's fd). gd = 0 means the inflow does not drive firing.
- gk commit coupling (FOOD1's COMMIT): at each trial end, if the trial brought no gain, only (1-gk) of that trial's weight change is kept;
  gk = 0 means every change is kept. (FOOD1 holdout, both machines: SIGNAL .984, COMMIT .859, ENERGY .05, NONE <= 0.)
- copy threshold, copy fraction, newborn bank (life history), and K (body size).
- All the E0/RG law and cell genes are heritable too. Nothing is selected by us: a gene persists only if its carriers persist.

## 5. Seeds (FOREVER showed that from-scratch bodies never invent learning in time)
- Arm L: the RG + TH7=0 learning cell (G[18..20,23,24] = 98304, 65208, 49152, 32768, 65536; TH[7] = 0).
- Arm E: the E0 cell (TH as frozen, TH[7] as is).
- Coupling genes start at gi = gd = 0 (so evolution has to FIND interoception or drive), plus one arm started at small nonzero values.

## 6. Readouts (written before any run)
- Persistence: lineage survival time, arena occupancy, bank flux, births and deaths per sweep.
- Gene trajectories by lineage: gi, gd, copy genes, K, learning-law genes.
- Does persistent life keep plateau (S5), homeostasis (S6) and learning? Measured on lineage samples with the frozen holdout v1
  (learning on vs off), never used as fitness.
- Semantic information (Kolchinsky & Wolpert 2018): clone a persistent body; in the clone, scramble its correlations with the world
  (permute its line meanings; second variant: shuffle its weights). Run both in an identical single-body arena with the same grant.
  The persistence drop (intact minus scrambled survival and bank) = meaningful information. This is our operational test of
  "RAM means something to ELI".

## 7. Controls
Copy error 0 (no evolution); random reaper; plasticity-off lineage seed; interoception forced to 0 (gi locked); no-world vs flow;
arena size and grant Q sweeps; bit-exact smoke hash on Mac and Aster.
- SWITCHES-OFF CHECK (Aster point 4; s1_offcheck.py; DONE on the Mac 12-10): NS = 1, world 0 (background only), no grant, no run/spike
  cost, no rent, no copying, gi = gd = gk = 0, RG genes 23/24 = 0, with wus = 0 and TH[10..14] = 0 in BOTH: the arena reproduces the E0
  cell law (eli2_body.trials, cue 0, T = 40, 50 trials) tick for tick. All 600 final weights identical (sha 3129daa84568199c both); the
  weights moved (600/600 changed, mean |dw| 718), so the match is not trivial. Frozen setup sha and smoke sha are added at freeze.

## 8. Predictions (written now)
- FINDING ALREADY (calibration v0.4, 12-10): with an equal grant and no world, the population settles where each share = run + rent:
  no surplus -> no copies, no debt -> no deaths. A stable, UNCHANGING population: without unequal fortune there is no turnover and no
  evolution. Agreed with chat 13: NOT fixed. No aging, noise or death rule is added to force turnover (that would be us deciding).
  If YOKED also shows no turnover at some split, that is reported too.
- DECISION RULE (Aster point 1, pre-registered): n = 8 independent arena seeds per arm (test seeds disjoint from calibration). Each FLOW
  run is paired with a YOKED run that replays its own inflow, and with NO-WORLD and copy-error-0 runs on the same seed. Horizon H sweeps
  (section 10). Statistic per seed: the mean of gi (and separately gk, gd) over all living bodies, logged every 1000 sweeps and averaged
  over the last 20% of H (bodies weighted equally, so lineage-weighted by occupancy). 'Rises in FLOW only' = the paired difference
  FLOW - X > 0 in >= 7/8 seeds (sign test, p = .035 one-sided) AND mean difference > 2 SE, for EACH X in {YOKED (primary), copy-error-0}.
  NO-WORLD is NOT in the rule (see below); it is reported descriptively (occupancy, births, deaths, gene means).
  Anything less is reported as not supported. The sign of gi is reported and tested the same way (prediction: gi > 0 in FLOW).
- LEARNING KEPT: at sweeps 25/50/75/100% of H, 16 living genomes per seed are sampled (slot order) and scored on the frozen FOOD1 holdout
  battery v1 (fresh worlds, S = 256, learned = learning-on minus learning-off, NEG + POS), using their law genes (G, TH, PH). Never fed
  back. 'Kept' = FLOW learned score at 100% H >= the seed genomes' score minus 2 SE; compared between arms with the same paired rule.
- Joint (12-10, before any test run): gi and/or gk rise from 0 in FLOW only; not in YOKED, not in NO-WORLD, not with copy error 0.
  If they rise in YOKED too, it is income, not contingency. If they rise nowhere, copying alone does not make the loop (informative null).
- Mac: no-world → learning is lost (it costs ticks and pays nothing); flow → learning is kept.
- Aster: gi is selected UP in the flow arm and drifts in the no-world arm.

## 9. Prior work (cited, not re-verified here)
Tierra (Ray 1991); Avida (Lenski et al. 2003; NOT score-free: it rewards logic tasks with CPU); Ganti chemoton; Maturana & Varela autopoiesis; Pross dynamic kinetic stability (DKS);
Flow-Lenia; Agüera y Arcas et al. 2024 "BFF" (self-replicators emerge from random programs with no fitness function);
Kolchinsky & Wolpert 2018 (semantic information, viability-based).

## 10. Open choices (fixed before freezing by a calibration run that is NOT the test)
C_run, C_spike, Q, Z, B, mu, R, the flow size.
- Viability is judged on FLOW and YOKED (NO-WORLD may be a stable no-turnover population by design; reported, not required).
- Calibrate for VIABILITY ONLY (chat 13, 12-10, per "decide nothing"): the seed population, both seeds pooled, neither explodes nor dies
  within the calibration horizon at mid density. The economy is set at the MIDPOINT of the viable range, not at its edge.
- Plasticity-off survival is a RESULT we report, never a calibration criterion. If learning pays in no viable economy, that is a
  finding for Brian and is not tuned away. (My first draft's target, "plasticity-off cannot sustain", built the answer in. Withdrawn.)
- Calibration uses seeds disjoint from every test seed. The chosen numbers AND the measured viable range go into the frozen protocol.

## 10a. CALIBRATION RESULT (viability only; seed 900_001; 100k sweeps; NS = 64; logs stay1_calib_v05.log, stay1_calib_refine.log)
- v0.1-v0.4 found design faults, each fixed BEFORE any test run and recorded here: no deaths under an equal grant (-> RAM rent);
  dormant bodies living on the grant (-> rent = run cost, Q < NS x rent); seeds unable to reach the late flow window (-> t0-9 primary).
- v0.5 (t0-9 and t15-24 x split 1:1, 3:1 x gamma .9/1.2/1.5 x FLOW/COIN), refined at t0-9, 3:1, gamma 1.0-1.4:
  t0-9, 3:1: gamma .9 turnover but pop 14-18 (< 25% floor); 1.0 OK (pop 17-25, 98 births); 1.1 OK (23-30, 157/156); 1.2 OK (31-44,
  226/214); 1.3 fills to 64; 1.4-1.5 full and frozen. VIABLE RANGE gamma 1.0-1.2 (FLOW and COIN agree).
  t15-24 (secondary), 3:1: FLOW unviable at every gamma (static); COIN viable at 1.2 -> 'seeds cannot reach the late window' (finding).
- CHOSEN (midpoint): window t0-9, split 3:1, gamma = 1.1, rent = run cost, copy cost 2000 run-ticks (25 milli-ticks/byte), R = 50,
  C_spike 50, Z 200, mu .01 per byte, NS = 64, nbank 200_000, copy threshold copy cost + 200_000, copy fraction .5.
  Secondary arm: t15-24 at the same numbers. Test seeds disjoint from 900_001.

## 10b. Run budget (Aster point 5)
GENERATIONS (chat 13): generation time = mean population / birth rate = 27 / 0.00314 per sweep ~ 8,600 sweeps (calibration, gamma 1.1).
H = 2,000,000 sweeps -> ~230 generations per lineage. A null at this H means 'not within ~230 generations', NOT 'never'.
Mutation supply for gi: 4 bytes x mu .01 = 4% of births -> ~250 gi mutants per run; neutral fixation ~1/27 each -> ~9 neutral
fixations expected with NO selection. gi WILL move by drift; only the paired FLOW vs YOKED contrast separates selection from drift.
Mac M5: ~1,750 sweeps/s per run on 3 threads at this population -> ~19 min per 2M-sweep run. Runs: 8 seeds x FLOW, YOKED, COPYERR0
at H, plus NOWORLD and LATE (descriptive) at H/4 = 500k. 4 runs in parallel (12 threads). Aster: to be measured with the
smoke (same code); replication of all 32 runs, or of the paired seeds 0-3 if time is short (agreed before running).

## 11. Energy in real units (option; outside the frozen kernel)
The bank stays in ticks, so exact replay holds. Per machine, a measured joules-per-tick calibration is LOGGED beside it and never fed
back. Aster: RAPL package/core energy_uj (needs read access from Brian). M5: powermetrics (needs root, so Brian's password) or IOReport
counters (no root, but a private Apple API; needs Brian's OK to add a reader). Food in biology is electrons → gradient → ATP; here it is
wall electricity → cycles. The logged J/tick makes that link measurable without letting host noise into the body.
