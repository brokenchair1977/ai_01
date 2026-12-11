# DCR rung 3 on the iPad third body: memory keeping in the CONTACT (pre-registration, 12-11)
From Brian's question (what stops biology forgetting?): MEMORY_KEEPING_DERIVATION.md. Rung 2 showed no content-free GATE both learns and
protects, so protection goes into the contact law. Body dcr_body.py (port still bit-exact with mem off). Runner dcr3_run.py. Copies only, no reward.

## Laws
- **M1 LATCH** (biology: self-renewing bistable loops, e.g. CaMKII/PKMζ): every LP-th plastic tick each output contact moves 1 LSB toward
  the nearer of two levels w0/2 and 3·w0/2 (w0 = 1235 LSB, mid w0). Contact physics: runs whatever the gate does, and is not counted as
  a learning update (the yoked twin has the same latch). LP ∈ {1, 8, 64} (one basin crossing per ~10 / 80 / 640 episodes; background
  erased the bias within ~200 episodes in DCR v0).
- **M2 CASCADE** (biology: consolidation makes synapses less plastic): visible change = dlt >> depth; depth (0..4) +1 after K same-
  direction actual changes, −1 after K opposite (direction flips at depth 0). K ∈ {4, 8, 16, 64}. Smoke (seed 999M, mechanics only):
  at K 8 the mean depth reaches 3.95/4 within one life and actual changes fall ~25×: pushes are mostly one-signed, so the cascade may
  freeze learning too. K 64 was added before freezing to bracket this.
- Each law with gate none and with the activity gate.

## Design
Phase 1: S=64, seeds 124M, all rows + refs (none, activity, act_off_delay ceiling, off). Selection: among M rows with D0 ≥ activity
D0 − .03, top 2 by D1000. Phase 2: S=256 fresh seeds 125M, the 2 picks + exact-count yoked twin each (same contact law, random timing)
+ refs. PASS per pick: D0 ≥ activity D0 − .03 AND D0 ≥ its twin's D0 AND D1000 ≥ ceiling D1000 − .03. Shipping additionally needs the
age bench (Aster), since η×.75 failed only there.

## Predictions
- M1 at LP 8-64 keeps D1000 near the ceiling while learning near activity; LP 1 may block learning (pull beats learning events).
- M2 at small K freezes (smoke); K 64 is the live candidate.
- With the activity gate, both do better than ungated (fewer background pushes reach the contact).
- Risk (age bench): a latched or deep contact is harder to reverse, so old bodies may relearn worse.
