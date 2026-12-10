# EQ1: equal-cost reversed-choice test, frozen 12-10 (copies only; the live ELI, its state and the shared kernel are untouched)
Setup fingerprint: sha256(eq_run.py + eq_body.py) = 540a8080f2a2c8737a94419c140ce804cfd56c18fb8eea17349b5db81c893c80
Smoke: `python eq_run.py smoke` must print smoke hash 16edd57d181225e18333e3dbc3e4378db25d3d621ea8a517a9d7010363000779
Needs ../eli2_body.py and ../genome.npz (eli2/ on the same branch). Run at default QoS on the Mac.

## World and body
- **Body:** the E0 cell law and genome. There is NO food and NO reward: the food terms TH[10..14] and wus are absent, so the kernel reads no value.
- **Outputs:** two mirrored output cells (same law, separate weights and traces). Action = the cell that fires more in t 0..24; a tie is decided by a counter-rng coin and logged.
- **Episode (60 ticks):**
  - t 0..14: context 1 or 2 (8 lines each, line roles index-permuted per world).
  - t 25: the consequence. No input t 25..34.
  - t 35..49: perturbation (9 P-lines at .3) in the present arm; background only in the absent arm.
  - t 50..59: rest.
- **Consequence, same immediate work (600 cell-state writes):**
  - PRESERVE writes each cell's transient state back unchanged.
  - ERASE writes plateau h, potential v, trace xbar and last spike to 0.
  - Weights, wiring and dth are never touched.
  - No value or scalar about preservation goes back to the body.
- **Mapping:** which output preserves is set by world parity (labels balanced) and REVERSED at trial 1000 of 2000.

## Grid (frozen)
- seed 71_000_003, worlds 0..63.
- Laws: TH7 as is, and TH7=0.
- Perturbation: absent / present.
- Conditions:
  - master: its own action decides the consequence;
  - yoked: the master's consequence sequence, its own action ignored, same inputs;
  - learn_off: master with learning off.
- Probes every 100 trials, at the identical fixed input for every arm. Learning is frozen; 10 reps × 2 contexts. Three start states:
  - current state;
  - transient state cleared (v, h, spikes, xbar, eligibility, output and pool scalars);
  - cleared plus dth reset (only learned weights and wiring remain).
- **Logged:** per-trial action, tie, consequence, plateau mass before and after, events t 25..59 (full window cost), and context separation in the perturbation window (analysis only).

## Calibration (forced exposure, learning off, 8 worlds × 400 trials), before the freeze
- PRESERVE: context decodable .99 in the perturbation window; work t25-59 598 events.
- ERASE: context decodable .49 (chance); work 679 events (13.6% MORE; erase is not cheaper later).
- Input bursts of equal spike count (2-8 ticks, all lines or the context lines) could NOT erase the context (decodable ≥ .95). The plateaus are robust to input, so the consequence was moved to a direct state write. See CALIBRATION_NOTES.md.

## Readouts and kill conditions (decided before the run)
- **P(pres):** the probe share choosing the action that currently preserves.
- **Differential persistence** needs ALL of:
  - master P(pres) after learning above .5, AND above yoked and learn_off;
  - it flips after the reversal;
  - it is present in the cleared probes (stored in weights);
  - it is equal with perturbation absent and present.
- **Capability use:** the effect appears only with the perturbation present.
- **Attractor:** the bias is present in current-state probes only.
- **Threshold history:** the bias is present in cleared probes but gone when dth is reset.
- **Interpretation is false if:** yoked ≈ master; or learn_off ≈ master; or there is no flip after the reversal; or the effect is within world-to-world noise (paired SE).
- **Positive control:** the 2-factor law must change the weights at all (w drift reported). If no arm moves, it is a null for this law, not for the idea.

Run ID on Aster: EQ1_ASTER_20261209_2356
