# DCR rung 4 — viability check (before any tag-and-capture grid)

Host: cloud x86 Xeon, 4 vCPU (NOT the iPad). Script `dcr4_viability.py`, seeds 126M, 8 worlds,
arms `none` and `activity`. Log `dcr4_viability.log`, numbers `dcr4_viability.json`.

## Question (from DCR4_DERIVATION.md, Mac theory)
A local latch can tell the lesson from drift only if some window T <= one episode gives
sqrt(T)*mu/sigma >= 3. Signal = mean learned dw over a window, on contacts chosen as the top
quartile on odd training episodes and measured on even ones. Noise = std of the same window
during the delay (drift only). A population sum over all 600 contacts is reported as well.

## Result
| arm | best per-contact SNR (window) | best population-sum SNR (window) | needed |
|---|---|---|---|
| none | 0.022 (t0, T15) | 0.049 (t0, T5) | 3 |
| activity | 0.032 (t0, T10) | 0.061 (t35, T20) | 3 |

No window reaches 3 for one contact or for the sum of 600 contacts. The best is about 50-100x short.
The SNR also does not grow with T (it is flat from T=2 to T=60), so the lesson is not a small
steady push buried in noise. It sits at the drift level.

## Verdict
NOT VIABLE. In this world, no local coincidence rule can tell lesson from drift, so the
tag-and-capture grid is NOT run (it was gated on this check). This is the rung-4 result:
**the world needs a stronger lesson signal.**

Routes (Mac): (a) a rare, big lesson-time third factor; (b) a population-level slow state per
output unit. The flat-in-T SNR points to (a): the consequence window has no input, so nothing
local marks it. The lesson has to arrive as a signal of its own.
