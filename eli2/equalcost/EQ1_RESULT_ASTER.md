# EQ1 result: Aster run EQ1_ASTER_20261209_2356 (eq_full.json sha256 6b09fd28…1709)
**NULL, and the test design was not able to show an effect. It is not evidence against the idea.**
- **No preference anywhere.** Probe P(choose the currently-preserving action) stays .48–.52 in every law and arm, before and after the reversal, from current, cleared and cleared+dth states. There is no flip. master − learn_off is within ±.02 (SE ~.01) everywhere.
- **Fault 1: the yoked control was identical to the master by construction** (difference exactly 0.000). Same body, same inputs, same consequence stream, so a deterministic body follows the same path. The test had no real yoked control.
- **Fault 2: 60–90% of decisions were ties** (coin flips). Without food the output cells rarely fire in the decision window. The action readout carried almost no signal from the body.
- **Learning happened (positive control passes).** w mean .019 → .28 (TH7 as is, absent) / .16 (present) / .13 and .07 (TH7=0). So the weights moved, but not in a way that showed up as choice. TH7 as is drifts strongly without food: the food-gated brake is gone.
- **Context was held.** Context separation in the life stays .70–.75 (forced erase gives chance), so the consequence was real.
- **The cost ledger (Mac's covariate) is moot here.** There is no preference to explain. The work difference between actions is logged per block.
- **Fix:** EQ2 (equalcost2/PROTOCOL_EQ2.md), with a partner-body yoke and a drive-based symmetric readout.
