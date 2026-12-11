# DCR rung 5 — route (a), erase as a third factor: PRE-REGISTRATION ONLY

Status: HELD. Nothing is ported into dcr_body.py, and nothing runs until Brian decides whether
erase-as-third-factor fits within "no reward". This file only fixes the test in advance.
Host for any later run: cloud x86 Xeon, 4 vCPU (NOT the iPad).

## Source
The Mac's route (a) (from_mac/route_a/, relayed by chat 14; the files are not on this branch yet):
the world's physical erase depresses the chosen output's contacts by S x (pre-post coincidences).
Mac findings to replicate on the iPad body:
- about 2 contingent erases take D0 to 96/96 in every world, and quiet D1000 stays at 96;
- the same erase count, yoked from another world's schedule, gives no learning;
- performance erodes under non-contingent erases (S128: 92 -> 84 as p goes from .05 to .50);
- dense fast plasticity during the delay inverts the effect.

## Rule on this body (to port exactly, once the Mac code is readable)
At each erase event in the consequence window, for the output chosen in that episode:
w[j,k] -= S * c[j,k], where c[j,k] is the pre-post coincidence count in the episode's eligibility span.
Integer arithmetic and a new fingerprint, as always. The port is checked bit-exact against
dcr_body with route (a) off (dcr_check 6/6).

## Grid (fixed now)
Seeds are fresh: phase 1 uses 127M with S=64 worlds; phase 2 uses 128M with S=256 worlds and the confirm pick.
- S in {32, 64, 128}
- Fast layer: off | RG dense | activity gate
- Arms:
  1. contingent erase
  2. YOKED twin: the same erase count and timing taken from another world's schedule
  3. NON-CONTINGENT erases added at p in {.05, .20, .50}
  4. LESION: S = 0
  5. learning OFF
- Measures: BIAS at D0 and D1000 (quiet), erase count per world, and drift flips of the slow
  bit, logged in the run.

## Pass rules (fixed now)
- PASS needs all three:
  - contingent D1000 >= +.30;
  - contingent minus yoked >= +.25 at D1000, with a 95% bootstrap CI above 0;
  - lesion and learning-OFF rows within +-.05 of 0.
- Separately reported, not part of the pass: whether the effect still holds with the RG dense fast layer
  on (the Mac predicts it inverts).
- Fail or pass, both get reported, and the result is never shelved without Brian's OK.
