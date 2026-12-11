# DCR rung 5 result: route (a) vs route (b). Host: cloud x86 Xeon, 4 vCPU (NOT the iPad)
Pre-registered: DCR5_ROUTE_A_PREREG.md (c7e48b6). Logs: dcr5_phase1.log, dcr5_phase2.log. Phase 2: S=256, seeds 128M.

| row (phase 2) | erases/1000 | D0 | D1000 | yoked D1000 | noisy delay p .05/.20/.50 | verdict |
|---|---|---|---|---|---|---|
| A_S32_off (route a, fast layer off) | 3.4 | +.500 | +.500 | .000 | +.446/+.414/+.407 | **PASS: WINNER, moves on** |
| B_b4_none (route b) | 220 | +.319 | +.024 | +.028 | +.03 | FAIL (note) |
| AB_S64_b4_none | 987 | -.500 | -.500 | -.012 | -.50 | FAIL (note) |
| refs off/none/act (lesions) | ~500 | -.02/+.15/+.16 | -.03/+.02/-.06 | | | |

Route (a): cont - yoked = +.500, CI [+.462, +.541]; lesion |D1000| .028.

Notes (phase 1, S=64):
- Route (a) with the fast layer ON learns at D0 (+.500), but the quiet delay inverts it. RG dense gives D1000 -.04 to -.07;
  the activity gate gives -.20 to -.28. This replicates the Mac: dense fast plasticity during the delay undoes the third-factor memory.
- Route (b) learns somewhat at D0 (gain 1/8: +.33) and is gone by D1000. Gain 1 goes the wrong way (-.34). This matches the rung-4 population SNR.
- A+B locks onto the erased output (-.500, ~987 erases/1000): the slow drive state runs away against the depression.
- Erosion with non-contingent erases (route a): .446 -> .407 as p goes .05 -> .50, milder than the Mac's S128 (92 -> 84 of 96).
