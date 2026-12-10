# E1/E2/E3: exact event-driven learning (iPad session, 12-10)
**HOST for all timings: cloud x86 container, Intel Xeon @ 2.30 GHz, 4 vCPU (load avg ~4 during timing: M2 ran alongside). NOT the iPad.**
Rule 4 order: derive (theory) → symbolics → small test → bigger. Both clamp treatments were tried.

## Why the RG law could not be event-driven (measured)
Numpy probe, RG genes, trial end: median contact trace xbar = **8 LSB**, the round-to-nearest dead band 0.5/(1−ax). No contact is ever exactly
quiet (only the 14 dead cells, 2.4%). And per-tick per-contact stochastic rounding changes every weight individually.

## E1 + E2: the law restated (equivalence bench, pre-registered: `e_grid.py`, S=1024, fresh seeds 107M, TH[7]=0)
- E1 `tz`: per-contact decays (xbar, e, h) round toward zero, so quiet = exactly 0.
- E2 `det`: Q48 weight with a deterministic 32-bit carry instead of random rounding.

| law | score | gap45 | cue10 | decoy | burst | cue10_dec | base | max row diff vs RG |
|---|---|---|---|---|---|---|---|---|
| RG | .7116 | .439/.852 | .219/.717 | .643/.895 | .979/.955 | .223/.648 | 1/.969 | — |
| RG+tz | .7125 | .439/.844 | .225/.721 | .650/.895 | .979/.955 | .225/.650 | 1/.967 | .008 |
| RG+det | .7117 | .434/.850 | .227/.721 | .643/.895 | .979/.955 | .219/.650 | 1/.967 | .008 |
| **RG+tz+det** | **.7134** | .441/.846 | .232/.723 | .648/.895 | .979/.955 | .225/.650 | 1/.967 | **.013** |
| RG+tz+det, learning OFF | .260 | .002 NEG | 0 | 0 | 0 | .002 | .031 | |
**PASS** (rule: every row within .03, score within .01). Hash, world 1, 10 trials, RG+tz+det: `23aa1ec24f0674126ce691ee46157f16013d31bb14e8d5170c6a33a257432dbb`.
Not yet run through Aster's drift/age/EQ2 benches. It changes the rounding at exactly the place the drift fix was found.

## E3: the event form (`e3_event.py`, derivation `e3_symbolic.py`)
- **Symbolic (sympy):** with xbar=e=h=0, no spike, no food, TH7=0, the 16-term dw reduces to `m16(TH5,so) + m16(TH6,ybar)`. It is broadcast-only and the same for every quiet contact, and e stays 0.
- **Fuzz:** quiet h stays 0 (200k cases). The bounded fast path matches the clamped walk (20k sleeps). The **monotone closed form** `min(W + ΔA, CAP)`
  is exact whenever TH5, TH6 ≥ 0 (true for this genome; 20k/20k).
- Food ticks wake every contact. Every R ticks all contacts sync.
- **Small test:** 12 worlds × 10 trials, same hash as dense. One real bug found and fixed: the base kernel reuses `j` as a loop variable, which clobbered the tick counter.
- **Bigger:** 48 worlds (6 conds × 8) × 90 trials: **0 mismatches**, with R = 4096 and with R = 64 (3080 forced epoch syncs). Monotone path: 0 replays.

## Cost (this host only), one world, gap45, 90 trials, warm, best of 5
| form | ns/tick |
|---|---|
| dense (RG+tz+det) | **12 436** |
| event (exact) | 37 373 |

**Reading:** exactness is achieved, but on today's body the event form is 3× SLOWER. Only ~35% of contacts are ever quiet, because a firing cell's
trace takes ~170 ticks to decay to 0 under toward-zero rounding, while cells fire every ~25 ticks. So learning in this body is
intrinsically ~65% dense, and per-contact wake bookkeeping plus lost vectorization cost more than the third they skip.
**The event form pays only when most cells are silent:** large, sparse, multi-tile bodies. That matches Aster's placement prereg (today's body is a
CPU-cache organism). It's kept as a proven-exact path for that body. Dense stays the reference for this one.
Next physics question this raises: the trace length (170 ticks to true zero) is set by integer rounding, not by function. A bench of a shorter
true-zero horizon (e.g. a subtractive floor) would show whether function survives a sparser trace. That is a law change, so it needs its own grid.
