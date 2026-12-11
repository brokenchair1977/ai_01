# N8: is RG's learning rate too high? Rate vs thrum gating (iPad session, 12-10)
**Host: cloud x86 container (Intel Xeon @ 2.30GHz, 4 vCPU), NOT the iPad.** Grid + decision rule committed before the run (ce1cf3f, n8_eta.py).
RG + TH7_0, S=1024, fresh seeds 115M. η = G[22] (409244 × factor). Pair = NEG / POS. Data n8_eta.json.

| row | mean rate | score | gap45 | cue10 | decoy | cue10_dec |
|---|---|---|---|---|---|---|
| η ×1 (RG) | 1 | .7058 | .41/.84 | .16/.73 | .67/.89 | .22/.68 |
| η ×.75 | .75 | **.7210** | .41/.88 | .18/.76 | .67/.90 | .22/.68 |
| η ×.5 | .5 | .7181 | .42/.87 | .17/.74 | .68/.91 | .19/.67 |
| η ×.35 | .35 | .6933 | .38/.81 | .13/.71 | .61/.91 | .12/.67 |
| η ×.25 | .25 | .6492 | .33/.62 | .11/.61 | .52/.90 | .08/.64 |
| thrum P2, η ×1 | .5 | .7154 | .40/.87 | .16/.74 | .68/.92 | .17/.68 |
| thrum P2, η ×.5 | .25 | .6476 | .33/.62 | .10/.61 | .52/.90 | .08/.64 |
RG learning-OFF .2704.

## Verdict (pre-registered)
- **(a) RATE.** Dense η/2 .7181 vs thrum P2 η×1 .7154: |Δ| = .003 ≤ .01. And P2 η×.5 (.6476) = dense η×.25 (.6492). A periodic thrum is
  **rate-neutral**: it acts exactly like its mean rate. Skipping ticks neither helps nor hurts. N6's +.019 was the rate.
- **CANDIDATES** (score ≥ RG + .01, NEG within .03): **η ×.75 (+.015, every NEG row ≥ RG)** and η ×.5 (+.012; cue10_dec −.029, at the edge).
  The optimum is broad (.5-.75); below .35 learning starves.
- **Replicated independently by Aster** on the multi-tile kernel (1 tile: η .88 → η/2 .92; 4 tiles: .69 → .83).
- NOT shipped: η changes learning speed, so η×.75 goes to Aster for age/drift/EQ2 first. Any change to the v0.4 candidate is Brian's call.

## What it means for the Queen's thrum (N6 + N7 + N8 + Mac STAY0c)
- A *clock* thrum (periodic) = just a lower rate. No new function, no cost win on dense hardware.
- Mac STAY0c (64 worlds): a gate timed by the body's OWN activity bursts learns at half the updates, while random gating and plain η
  cuts at matched updates do not. So timing carries information only when the gate follows the body's activity, not a fixed clock.
- My as-needed (spike|food) gate also changed WHAT is learned (memory ↔ rejection), unlike the clock. Consistent picture:
  **the Queen supplies the slots, but WHEN to consolidate must be read off the body's state**, never scripted content.

## UPDATE 12-10 late (Aster, relayed): η ×.75 is NOT cleared
- Holdout on Aster (1024 worlds, seeds 116M): passes, ≥ RG on most rows (replicates this grid).
- EQ2: profile ≈ RG; one shift (post-reversal-early master − yoked cur +.043 → −.001).
- **AGE BENCH (64 bodies, seeds 68M): POS aged-vs-newborn margin −.49 ± .05 vs RG −.20 ± .03 (~5 SE worse); NEG −.19 vs −.13.**
  A slower learner wins on fresh holdout but OLD bodies relearn reversals worse than newborns.
- Shipping η stays. Lesson for the iPad grids: fresh-body holdout alone over-rates a lower η; the age bench must be part of any η rule.
