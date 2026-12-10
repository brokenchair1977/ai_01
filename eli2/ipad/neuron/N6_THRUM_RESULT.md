# N6: the Queen's thrum as an as-needed learning gate (iPad session, 12-10)
**Host: cloud x86 container (Intel Xeon @ 2.30GHz, 4 vCPU), NOT the iPad.** Phase 1 shared the CPU with M2 (timings noisy).
Grid, rule and derivation committed before the run (b77c385; THRUM_QUEEN_DERIVATION.md, incl. the cost addendum d439c00 written before results).
Base RG + TH7_0 (hash bd0c1b26). Pair = NEG / POS pass fraction. Data: n6_phase1.json, n6_phase2.json.

## Phase 1 (S=256, seeds 109M)
| row | score | gap45 | cue10 | decoy | cue10_dec |
|---|---|---|---|---|---|
| RG (every tick) | .714 | .44/.86 | .20/.70 | .63/.90 | .24/.70 |
| P2 η×2 | .716 | .44/.86 | .19/.71 | .61/.91 | .27/.71 |
| P2 η×1 | .727 | .45/.87 | .22/.70 | .66/.94 | .22/.70 |
| P4 η×4 | .711 | .47/.82 | .20/.70 | .59/.91 | .24/.73 |
| P4 η×1 | .650 | .31/.63 | .13/.60 | .49/.91 | .09/.66 |
| P8 η×8 | .682 | .45/.80 | .13/.67 | .52/.92 | .20/.70 |
| P8 η×1 | .530 | .23/.16 | .05/.43 | .19/.85 | .02/.62 |
| P16 η×16 | .464 | .38/.59 | .04/.52 | .10/.84 | .03/.61 |
| P16 η×1 | .411 | .38/.02 | .00/.41 | .03/.77 | .00/.59 |
| as-needed spike|food | .721 | .87/.59 | .13/.79 | .41/.97 | .16/.79 |
| food only | .350 | .30/1.00 | .00/.95 | .00/.86 | .00/.80 |

## Phase 2 (S=1024, fresh seeds 110M)
| row | score | gap45 | cue10 | decoy | cue10_dec | wall (S=64 gap45) |
|---|---|---|---|---|---|---|
| RG | .7085 | .43/.86 | .21/.72 | .62/.90 | .21/.69 | 2.30 s |
| P2 η×1 | **.7278** | .45/.89 | .18/.75 | .66/.93 | .21/.69 | 3.31 s* |
| as-needed spike|food | .7342 | **.94/.58** | .12/.81 | .44/.96 | .17/.82 | 2.33 s |
| P2 η×2 | .7084 | .43/.84 | .21/.72 | .61/.91 | .23/.69 | 2.24 s |
RG learning-OFF .2707. *noise: the same row took 2.31 s in phase 1.

## Verdict against the pre-registered PAYS rule
- **No row PAYS.** Cost is flat (±5%, inside noise) for every row, as the pre-result addendum said: the dw step is < ~10% of a tick here.
- Learning predictions held: P ≤ 4 with mean rate kept ≈ RG; P8 mild loss; P16 breaks (misses the 8-tick food window); without rate
  compensation P4 already hurts; food-only cannot learn (Hebbian ticks are needed).
- **As-needed (spike|food) fails the NEG rule** (cue10 −.09, decoy −.18) and trades long memory for rejection (gap45 POS .86 → .58,
  NEG .43 → .94). It is a different animal: it does not learn through the quiet ticks' depression, so it stays conservative.
- **Unexpected: P2 η×1 is +.019 over RG on fresh seeds with all NEG rows within .03.** That is half the mean learning rate. It says RG's η
  may be ~2× too high, a LAW finding, not a thrum finding. Next (Rule 4, try both): RG at η/2 every tick vs P2 η×1. If they match, ship
  the lower η into the candidate line (Brian's call); if P2 wins, the gating itself matters.

## What this means for "the Queen owns the thrum"
- A consolidation clock from outside the body works for learning down to every 4th tick. So the Queen CAN own it without loss.
- It buys nothing on cost until the body itself goes quiet between thrum ticks (N7 trace floor, running).
- Aster's caveat stands: N6 shows a Queen clock is SUFFICIENT, not that it is THE source of rhythm. Still a hypothesis.
