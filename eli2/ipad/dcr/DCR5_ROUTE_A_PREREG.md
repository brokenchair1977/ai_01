# DCR rung 5 — route (a), erase as a third factor: PRE-REGISTRATION ONLY

Status: RUNNING. Brian 12-11: "Try both and what wins moves on, others are notes." Route (a) and route (b) run side by side.
The route (a) port is bit-exact to the Mac's pure_body (dcr5_check.py: 8/8 MATCH, S 64/128, plastic 1/0). The old
port check dcr_check.py still gives 6/6 MATCH with tf off. Runner: dcr5_run.py (its header holds the final frozen grid).
Host for any later run: cloud x86 Xeon, 4 vCPU (NOT the iPad).

## Source
The Mac's route (a) (now on this branch: eli2/mac/route_a/pure_body.py, commit 96e560a):
the world's physical erase depresses the chosen output's contacts by S x (pre-post coincidences).
Mac findings to replicate on the iPad body:
- about 2 contingent erases take D0 to 96/96 in every world, and quiet D1000 stays at 96;
- the same erase count, yoked from another world's schedule, gives no learning;
- performance erodes under non-contingent erases (S128: 92 -> 84 as p goes from .05 to .50);
- dense fast plasticity during the delay inverts the effect.

## Rule on this body (to port exactly, once the Mac code is readable)
Exactly as in pure_body.py: at an erase (h, v, xbar and last spike set to 0; w, claws and dth untouched),
each contact k of the CHOSEN output is set to w[act,k] = clamp(w[act,k] - tfS*elg[act,k], 0, 65536),
where elg = the number of ticks t<25 in which cell k AND that output both spiked. tfS = 0 means off.
No reward, score or context is read.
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

## Grid as frozen at launch (supersedes the grid above where they differ)
- ROUTE (b), per-output slow state: each output unit keeps one integer b[j], added to its own drive every tick.
  At the end of each plastic episode, b[j] += (sum over its 600 contacts of the actual learned dw) >> (tf1-1), clamped to +-2^20.
  It never decays and reads no erase, reward or context. tf1 in {1, 4}, with the fast layer none or act.
- A+B: S64 with b4, fast layer none or act.
- Refs (lesions, tf = 0): fast off, none, act.
- Phase 1: S=64, seeds 127M, every row with a quiet delay. Picks = the best A, best B and best AB row by D1000.
- Phase 2: S=256, seeds 128M. Picks + refs; YOKED twin per pick (forced erase schedule from world (s+1)%S);
  non-contingent delay branches p in {.05, .20, .50} from the D0 state.
- PASS per pick: D1000 >= +.30; cont-yoked >= +.25 with the 95% bootstrap CI > 0; matching lesion ref |D1000| <= .05.
- WINNER = the passing pick with the highest D1000. It moves on; every other row is a note.
