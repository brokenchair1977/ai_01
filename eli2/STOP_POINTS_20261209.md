# CELL_EVO stop points (12-09 ~22:40). Brian: "stop all processes … all effort into new style (ELI2) … continue THAT evolution on my M4 iPad"

Every run below was stopped by order (kill + STOP file). Saved genome = runs/<run>/law_mean.npy, written at the last validation (gen 19, 39, …).
To resume: same env + `evolve.py runs/<new_name> <gens> <pop>` with X0=<the saved law or the original X0>. CMA restarts from that point (its internal state isn't saved).

| Run | What it tests | Stopped at gen | Saved genome | Resume from |
|---|---|---|---|---|
| Q8_T2b_from_R2wide | 8-bit body | 186/200 | gen 179 | finished in effect: its law_mean |
| T2c_from_T2bR2 | soft rhythm reward | 36 | gen 19 | weak; low priority |
| T3_gate_from_T2bR2 | beat as GATE (no push) | 9 | none | X0=runs/T3_seed/x0_q-1.73.npy (TEST=robust2t3_mb GENES=DDMT2B IMPORT=thrum3 MB_WIDE=1 SIGMA=.2) |
| T2E_plateau_aster | memory (plateau) cells | 5 | none | X0=runs/T2E_seed/x0_plateau.npy (TEST=robust2t2e_mb GENES=DDMT2E IMPORT=thrum2e MB_WIDE=1 SIGMA=.2) |
| ARM_A_layerlearn | layer learns too | 0 | none | X0=runs/arms_seed/x0_A_layerlearn.npy (TEST=robust2tr_mb GENES=DDMP IMPORT=arms MB_WIDE=1 SIGMA=.2) |
| CTRL_bigS | is evolution exhausted or noisy? | 0 | none | SPG=32 X0=runs/R2_wide/law_mean.npy (TEST=robust2tr_mb GENES=DDM IMPORT=arms MB_WIDE=1 SIGMA=.2), 120 gens, pop 128 |
| T2d_from_T2bR2 | gap-30 fitness pressure | 0 | none | X0=runs/T2b_from_R2wide/law_mean.npy (TEST=robust2t2d_mb GENES=DDMT2B IMPORT=thrum2d MB_WIDE=1 SIGMA=.2) |
| ARM_B_huge, ARM_C_scratch | 2000 cells / from scratch | never started | — | runs/queue_arms.sh lines |

Priority if resumed (iPad or later): T2E_plateau → T3_gate → ARM_A → CTRL_bigS. The rest wait.
Reference bodies kept: R2_wide, G_wide, T2b_from_R2wide (best thrum body), Q8 (8-bit). Frozen exam: holdout v1 (Mac, sha256 14c4eb0a…).
Still running on purpose: team_page.py (the live Aster↔Mac message page; tiny).
