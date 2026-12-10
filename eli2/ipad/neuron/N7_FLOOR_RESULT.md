# N7: trace floor, so the body can go quiet between the Queen's thrum ticks (iPad session, 12-10)
**Host: cloud x86 container (Intel Xeon @ 2.30GHz, 4 vCPU), NOT the iPad.** Grid + rule committed before scoring (n7_floor.py;
derivation TRACE_FLOOR_DERIVATION.md). Base: the E law (RG + tz + det + TH7_0, hash 23aa1ec2). Floor on xbar and e only.
Awake = fraction of contacts with xbar or e ≠ 0 per tick (gap45, 16 worlds, seed 114M). Pair = NEG / POS. Data n7_phase1/2.json.

## Phase 1 (S=256, seeds 112M)
| row | score | awake | gap45 | cue10 | decoy | cue10_dec |
|---|---|---|---|---|---|---|
| E (no floor) | .7088 | .56 | .45/.88 | .20/.74 | .63/.88 | .16/.65 |
| sub F=1/1024 spike | .7070 | .38 | .43/.88 | .19/.75 | .63/.88 | .16/.65 |
| sub 1/256 | .7043 | .31 | .41/.87 | .20/.73 | .60/.88 | .16/.67 |
| sub 1/64 | .7108 | .23 | .38/.86 | .24/.73 | .60/.91 | .20/.67 |
| cut 1/1024 | .7070 | .49 | .44/.88 | .20/.74 | .63/.88 | .16/.64 |
| cut 1/256 | .7037 | .44 | .42/.88 | .19/.73 | .63/.88 | .16/.65 |
| cut 1/64 | .7037 | .38 | .43/.87 | .19/.73 | .63/.88 | .15/.65 |

## Phase 2 (S=1024, fresh seeds 113M)
| row | score | awake | gap45 | cue10 | decoy | cue10_dec |
|---|---|---|---|---|---|---|
| E | .7085 | .56 | .42/.83 | .19/.70 | .63/.90 | .24/.70 |
| sub 1/64 | .7055 | **.23** | **.34**/.80 | .20/.72 | .65/.90 | .24/.70 |
| sub 1/1024 | .7065 | .38 | .42/.83 | .19/.69 | .63/.90 | .23/.70 |
| cut 1/1024 | .7085 | .49 | .42/.84 | .19/.70 | .63/.90 | .24/.70 |
E learning-OFF .2715.

## Verdict (pre-registered rules)
- **KEEPS: all three** (score within .01, cue10 / decoy / cue10_dec NEG within .03). P1 held: learning does not use the long trace tails.
- **PAYS-TOWARD-EVENT (keeps AND awake < .33): sub 1/64 only** (awake .56 → .23).
- Honest flag outside the rule: sub 1/64's gap45 NEG drops .42 → .34 (−.08) on fresh seeds (−.07 in phase 1). gap45 was not in the
  registered NEG list, so it passes by the letter, but it is the long-memory row and the floor shortens xbar's memory. Not hidden:
  it goes to Aster's age/drift check before anything ships, and the middle floor (1/256, awake .31) is the fallback.
- Timing: dense wall is flat (as expected: the dense loop visits every contact anyway). The win needs the EVENT form (E3) to skip the
  sleeping 77%. E3's quiet test is "xbar = e = 0 AND h = 0 (and no food, no spike)". CAVEAT: the awake counter here omits h (the plateau, τ 200), so E3's true awake fraction will be higher than .23; the next step measures it.

## Next (Rule 4)
E3 event form + sub floor: verify exactness (closed form between events is still exact: a quiet contact has zero traces) and time
dense vs event at awake .23. Prediction: event < dense for the first time (E3 broke even near 1/3 awake).

## E3 event form + floor (e3_check.py 8 90 4096 F; 48 worlds × 90 trials, seeds 108M; cloud x86)
| | floor | mismatches | hash | awake (incl. h) | dense s | event s |
|---|---|---|---|---|---|---|
| E law | 0 | 0 | 23aa1ec2… (unchanged) | .655 | 3.40 | 8.80 |
| E + sub 1/64 | 1024 | **0** | **3c32c307087ebdda9ae6ebedf1ffe2bfb920ad02649da40de4ba4dd3721434a4** | .337 | 3.64 | 5.77 |
- The floor keeps the event form EXACT (same hash dense = event on every world, zero replays). New fingerprint 3c32c307… for E + floor.
- With h counted, awake falls .655 → .337 (not .23: the plateau h, τ 200, keeps contacts awake). Event form speeds up 1.5×, but is
  still 1.6× slower than dense on this CPU at 600 contacts. **The prediction "event < dense" FAILED.** Two blockers remain:
  (1) h keeps a third of contacts awake; (2) the event form's per-awake cost is ~4× a dense contact's (bookkeeping).
- Next (Rule 4, try both): a floor on h too (risk: long memory, gap45), and a leaner event loop. Dense stays the shipping form meanwhile.
