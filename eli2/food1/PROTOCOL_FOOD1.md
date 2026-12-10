# FOOD1: what is the best food for ELI2? (frozen 2026-12-10, before any search result was seen)

Brian: "decide what the BEST food for ELI's life is, or FIND IT".
Copies only (food_bench/body_f.py, a copy of bench_drift/body_h.py). Live ELI, its state and the shared kernel are untouched.

## The candidate foods (what the world delivers on a "fed" trial, in the same 8-tick window)
| food | what arrives | machine meaning |
|---|---|---|
| SIGNAL | a scalar that drives the output cell AND is read by the learning law | the E0 "food" (baseline) |
| ENERGY | the same scalar drives the output cell only; the law never reads it | power supply, not a teacher |
| CYCLES | extra update substeps for the whole body (1..8 extra) | CPU cycles = metabolism |
| COMMIT | weight changes are kept only on fed trials; unfed trials roll back | RAM / persistence: the right to keep what changed |
| QUIET | fed window goes silent; unfed window gets extra noise | a predictable world ("love"): surprise costs cycles |
| NONE | nothing | floor |
| X+drive | CYCLES / COMMIT / QUIET plus the ENERGY drive | resource that also powers firing |

## Fair search ("find it")
- Each food gets the same budget: 20 generations x 16 bodies. Its own learning law (TH 16, PH 4), output drive gain G[7] and resource level are evolved.
- Start: the v0.4 candidate (RG + TH7_0).
- Train: 4 conditions (gap45, cue10, decoy, cue10_dec), S=128 worlds, new seeds every generation.
- Fitness: the mean of (NEG + POS)/2.

## Verdict (holdout.py)
- Fresh seeds 300M+, S=1024, all 6 conditions. "burst" and "base" were never trained on.
- Each food is also run with learning OFF. The "learned" score = on minus off. POS is partly free from input structure (A+B is more input), so NEG and learned are the honest numbers.
- Cost: events and CPU seconds.
- Best food = the highest learned NEG+POS on the holdout. Ties go to the lower cost and to the more machine-real resource.
- Then the winner goes through the age bench and EQ2 before anything is proposed for v0.4. Nothing goes live without Brian.
