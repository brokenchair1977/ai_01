# DCR rung 2 on the iPad third body: pre-registration (12-11). Gates that should CLOSE in background-only delay.
Same body/world/probes as DCR v0 (dcr_body.py: RG law on reward-free STAY0c world; port bit-exact to s0c_body with RG genes off, rechecked
after adding gmodes 5-7). Copies only, no reward. Runner `dcr2_run.py`, 256 fresh worlds, seeds 123M. Host named in output.

## Calibration (pilot seeds 122M, off-arm layer rate + open ticks per gate, 8 worlds; NO BIAS looked at)
Background-only delay layer fraction = 1095/65536 (1.7%) → chat 14's c = 1.5× = 1643.
| gate | open frac train | open frac delay | delay fall |
|---|---|---|---|
| abs c=1643 | .124 | .212 | −.71 |
| abs 2621 | .082 | .073 | .11 |
| abs 6554 | .030 | .001 | .96 |
| cnt ≥1 input spike | .473 | .397 | .16 |
| cnt ≥2 | .260 | .089 | .66 |
| cnt ≥3 | .155 | .013 | .92 |
| aff running avg (decay 61440) | .430 | .397 | .08 |
Agrees with the Mac's single-body calibration (relayed by chat 14): layer-rate floors fail, the input-count gate at c=3 passes the
open-ticks clause.

## Arms
activity (reference) | act_off_delay (ceiling) | abs c=1643 (spec arm; NEGATIVE control) + abs_yoked | aff running-avg + aff_yoked |
cnt2 + cnt2_yoked | cnt3 + cnt3_yoked | off. Each yoked twin: exact per-episode count of its own gate, train + delay, logged flush.

## CHECK (pre-registered, per gate)
delay open ticks ≤ 10% of training open ticks AND D0 ≥ its yoked twin's D0 AND ret1000 ≥ act_off_delay's ret1000 − .03.

## Predictions (before any score)
- abs and aff FAIL the open-ticks clause (calibration) and erode recall like DCR v0's activity arm.
- cnt3 passes the open-ticks clause. Its D0 may be LOWER than activity's (it opens on input, not on the layer's own burst, so it learns
  during the cue regardless of the layer's response); D0 ≥ its yoked twin is the open question. Retention: expected near the ceiling.
- cnt2 sits between: delay fall .66 → partial erosion.
- If cnt3 passes all three clauses, the Queen's slot can be "something arrived from outside": content-free, no reward, no program in the body.
