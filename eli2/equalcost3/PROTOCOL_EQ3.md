# EQ3: why does the master learn to prefer ERASE? (Mac design and run, 12-10; Aster replicates the frozen commit; Codex audits)
Frozen before any EQ3 run. Body eq3_body.py = EQ2 body (da43e9b) plus switches that are bit-exact OFF (`eq3_run.py eq2check` reproduces
EQ2 smoke 5a309b7f...). Fresh seed 73_000_013, 128 worlds, 2000 trials, reversal at 1000, probes as in EQ2. Copies only; no food, no
reward, no budget in the learning path or anywhere else; live ELI untouched.

## Arms (each law: TH7_asis, TH7_0)
Every arm has the SAME episode length (80 ticks) and the same per-tick input draws (counter rng by tick and line), so the later-input
schedule matches across arms; only when the 9 P-lines receive +cue moves.
- none: no perturbation. early: perturbation t35-49 (EQ2 timing). late: perturbation t55-69 (20 ticks after the consequence window).
- Every timing arm has master, yoked (partner-master consequence stream, EQ2 design), learn_off, and the reversal at trial 1000.
- Mechanism arms (master): plasticity ON IN ONE WINDOW ONLY: D decision t0-24, C consequence t25-34, G gap 35..pstart-1 (late only),
  P perturbation, R rest; ez25 = eligibility E zeroed at t25 (all windows plastic). (Window split proposed by Aster in chat 13.)
- Logged per trial (master and all arms): applied dw chosen-minus-unchosen per window; at perturbation onset (pre-delivery): E sum
  and ybar of the chosen and unchosen output; FRESH output spikes 35..pstart-1; output spikes and drive t>=25; plateau mass t25/t35.

## Pre-registered readouts (eq3_analyse.py, committed with this file)
Primary D = master minus yoked P(choose the preserving output), cleared probe, trials 500-999, paired over worlds.
- R1 timing: TIMING MATTERS if |D_late - D_none| <= .5 |D_early - D_none| and |D_early - D_late| > 3 SE; TIMING IRRELEVANT if
  |D_early - D_late| < 2 SE and < .25 |D_early - D_none|; else PARTIAL.
  (Concern noted: output traces decay to ~0 within 10 ticks already, so a timing effect would point at fresh activity or plateau, not traces.)
- R2 traces: report pre-delivery E, ybar and fresh output spikes, early vs late (descriptive; tests the concern above directly).
- R3 carrier: a single window CARRIES the bias if same sign as the full master, |B_W| >= .5 |B_full| and |B_W| > 3 SE (B = P - .5).
- R4 eligibility: E NEEDED if |B_ez25| < .25 |B_full|; E NOT NEEDED if within 2 SE of B_full; else partial.
- R5 dw split: descriptive, master trials 0-999, by consequence.
- Gates: yoked and learn_off |P - .5| < .05 and ties < .05 in every arm; an arm failing a gate is reported and not interpreted.
- Not a pass/fail of "values": EQ2 already falsified preserve-own-capability here; EQ3 only locates the mechanism.
