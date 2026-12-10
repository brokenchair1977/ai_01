# STAY0b: is the parent's learned organisation REBUILT by a daughter from the genome, or only carried by a snapshot? (Mac, 12-10)
Codex audit step (ii) for STAY. Frozen with s0b_analyse.py before the full run. Copies only; no food, no reward; live ELI untouched.
Body = stay0a/s0_body.py with every switch off (bit-exact EQ2 body). EQ2 reward-free world, 60-tick episodes, no perturbation, no reversal.
Fresh seeds: build 76_000_023, parent experience 76_100_029, daughter experience 76_200_031. 64 worlds × 2 laws, 1000 trials each.
- parent: born from the genome, lives 1000 trials.
- snapshot daughter: the parent's full final state copied (storage, not reproduction), then lives its own 1000 trials.
- rebuilt_samedev: birth() from the same genome with the same development seed (same wiring), then its own experience.
- rebuilt_newdev: same genome, a new development seed (different wiring and line roles), its own experience. This is a real offspring.
- rebuilt_off: same newborn with learning off (development alone).
Metric BIAS = the learned EQ2 consequence bias on the cleared probe. Verdicts are interpreted only where the parent learned
(parent late minus rebuilt_off late > 3 SE):
- snapshot CARRIED if its t0 bias is within 2 SE (+.02) of the parent's late bias.
- each rebuilt daughter: REBUILT if its late gain over development is >= .5 of the parent's and > 3 SE; NOT REBUILT if <= .25 or < 2 SE;
  else PARTIAL. Also reported: per-world correlation with the parent (is the SAME organisation regrown, or just the same average).
