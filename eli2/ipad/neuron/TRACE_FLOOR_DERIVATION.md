# Trace floor + Queen-timed traces (derivation v0, iPad session, 12-10). Grid NOT yet registered.

## Why
- E3: the exact event form is 3× SLOWER than dense because ~65% of contacts are awake: a decaying trace takes ~170 ticks to reach a true
  zero (tz rounding), while the inter-spike interval is ~25 ticks. So almost no contact is ever quiet.
- Thrum addendum: gating only dw saves ≤ ~10%. The cost is the input sum + per-tick trace updates.
- So for the Queen's thrum to pay, the BODY must be quiet between thrum ticks. That needs traces that reach a true zero quickly.

## Law (two arms, Rule 4: try both)
- F-sub (subtractive floor): after decay, x ← sign(x)·max(|x| − F, 0). Exponential decay plus a linear leak; the trace dies once
  a·x < F/(1−a), i.e. after ≈ τ·ln(x0(1−a)/F) ticks. Exact iteration for one spike on xbar (τ 16): F = 1/1024 spike → 65 ticks,
  1/256 → 44, 1/64 → 25 (vs ~170 today).
- F-cut (hard cut): |x| < F → 0. Same horizon, discontinuous. Cheaper; biases small traces to zero.
- Applied to xbar and e only (h is the plateau memory, untouched). TH7_0, RG+tz+det base (so E3's event form stays exact: the floor
  is still a deterministic per-contact closed form between events: piecewise exponential then linear).

## Predictions
- P1: learning (score, NEG rows) unchanged for F ≤ 1/256: those tails carry < 0.4% of a spike's eligibility.
- P2: awake fraction falls from ~65% toward ~horizon/(horizon+ISI)-limited values: roughly 45-55% (F 1/256) and ~35% (F 1/64). Event form beats dense only below
  ~33% (E3's 3× overhead), so expect F 1/64 near crossover, not a clear win on its own.
- P3: combined with a sparse input sum (M1) and a Queen thrum on dw, the full win needs ALL three. No single knob pays.

## Grid (to be registered after N6 lands, so CPU isn't shared 3 ways)
rows: RG+tz+det; F-sub {1/1024, 1/256, 1/64}; F-cut {1/1024, 1/256, 1/64}; learning-OFF. Score + NEG rule as N6; plus awake fraction
from E3's stat counter and event-form ns/tick; host named.
