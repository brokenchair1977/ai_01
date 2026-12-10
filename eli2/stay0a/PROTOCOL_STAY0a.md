# STAY0a: does one ELI body repair or retain its responsive organisation after a lesion and/or a finite budget? (Mac, 12-10)
Frozen before any full run (Codex audit step (i) for STAY). Copies only: no food, no reward, no score read by the body; live ELI untouched.
Body s0_body.py = EQ3 body (b709405) + two switches that are bit-exact OFF: `s0_run.py offcheck` reproduces the EQ2 smoke 5a309b7f...
- Brownout (finite budget): each tick, layer unit k is not run with probability .25 (counter rng 7_100_000+k): no state update, no spike,
  no plasticity on its output weights. Deterministic, so it replays exactly.
- homeo=0 freezes threshold homeostasis. "frozen" arms = plasticity AND homeostasis off after the event (repair disabled).
World: EQ2 reward-free cue/consequence episodes (60 ticks, no perturbation, no reversal), seed 75_000_019 (fresh), 64 worlds, 2000 trials.
At trial 1000 the event: lesion = 30% of cells killed (claws, output weights, state zeroed; rng 9_500_000+k), and/or brownout from then on.
Arms (each law TH7_asis, TH7_0): intact, intact_frozen, lesion, lesion_frozen, brown, brown_frozen, lesion_brown, lesion_brown_frozen.
Before the event all arms of a world are the same life (paired).
Metrics, PRE = trials 500-999, POST = 1500-1999:
- DEC: layer HELD-context decodability from layer spikes t15-29, after the cue ends (no input then), leave-one-out nearest centroid per
  100-trial block. (A cue-window version was 1.000 in every arm in the dry run, so it was useless; replaced before freezing.)
  Not interpreted if every arm is > .97 POST (ceiling).
- RESP: output context responsiveness on frozen current-state probes: |#preserve-choices ctx0 - ctx1| / 10.
  Interpreted only if learning built it: intact PRE minus newborn (trial-0 probe) > 3 SE; otherwise reported as floor.
- BIAS: the learned consequence bias of EQ2 = P(choose the preserving output) on the cleared probe minus .5, taken in its learned direction
  (sign of intact PRE minus newborn). Interpreted only if that learned shift > 3 SE.
  (Added before freezing: in the dry run DEC sat at ceiling and RESP at the newborn floor; without food this body learns no
  context→action map, and its learned organisation is the consequence bias.)
Pre-registered verdicts per stressor S and metric (s0_analyse.py):
- hurt = intact_frozen POST - S_frozen POST (damage with repair disabled); gain = S POST - S_frozen POST (what repair adds).
- RETAINED if hurt < 2 SE. Else REPAIRS if gain/hurt >= .5 and gain > 3 SE; NO REPAIR if gain/hurt <= .25 or gain < 2 SE; else PARTIAL.
- Also reported: freezing alone (intact - intact_frozen) and the residual deficit (intact - S).
Prior evidence: alive (d) on the food-taught E0 body (50% loss: 4.89 with plasticity vs 3.35 frozen). STAY0a asks the same without food.
