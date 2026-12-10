# The Queen's thrum: rhythm as an as-needed LEARNING gate (derivation v0, iPad session, 12-10)

## Brian's idea (12-10)
Rhythm mattered in the biology phase (chemistry, finite life cycles). Past synthesis, in machine physics, the "thrum" can come from the Queen /
genome program, as an AS-NEEDED rhythm for wire-together-fire-together and all forms of long-term learning, so programs stay OUT of the body.

## Machine-physics grounding (measured, M1/E3)
On every host measured (cloud x86, M5), ~80% of a body tick is the dense 600-contact learning step (16-term dw + weight write). The traces
(xbar, e, h) are cheap per contact, and the dw evaluation + weight update are the cost. So the scheduling question is literal:
**the thrum decides on which ticks the body pays for consolidation.** The Queen owns the clock (CPU quota, scheduler). The body owns its
traces. A thrum tick is the Queen granting a consolidation slot. Nothing inside the body decides it, so it is not a program in the body.

## Derivation
Let the dense law apply Δw_t = η·dw(state_t) every tick. A thrum of period P applies, on ticks t ≡ φ (mod P) only, Δw = s·η·dw(state_t),
with s ∈ {1, P} (s = P preserves the mean rate).
- **Smooth terms** (xbar, c, ybar-driven: τ_xbar 16, τ_c 322): sampled every P ticks with s = P, the sum Σ η·dw is a Riemann sum of a
  function varying on scale ≥ 16 ticks. The error is O(P/τ) per window, so **P ≤ 4 should be indistinguishable; P = 8 mild; P = 16 visible**.
- **Food-gated terms** (m·xbar, m·e, m·w: the actual 3-factor learning) live only in the 8-tick food window. P = 8 samples it exactly once
  per trial; P = 16 misses it in half the trials. **Prediction: P = 16 loses learning (gap45, discrimination) even with s = P.**
- **As-needed thrum** (the Queen pays only when something happened: output spike or food): it keeps every food tick and every Hebbian
  coincidence (xbar·s, xbar·ybar), but drops the quiet-tick terms, notably the always-on sliding-threshold depression xbar·c, xbar·c²
  (θ −3.98, −3.93, c τ 322) and the bias terms. **Prediction: as-needed keeps learning but loses the anti-runaway depression, so weights
  drift up and discrimination may suffer.** A food-only thrum keeps only 3-factor learning (cheapest; prediction: worse, since Hebbian shaping is lost).
- Cost prediction: periodic P → learning cost ×1/P; as-needed → ×(fraction of ticks with a spike or food), ~25-40%.

## Rule (pre-registered in `n6_thrum.py`)
A thrum PAYS if: score within .01 of RG, every NEG discrimination row (cue10, decoy, cue10_dec) within .03 of RG, learning cost down ≥ 20% (ns/tick).

## Addendum (written after commit b77c385, BEFORE any N6 result was read): the cost prediction is wrong
Measured on the same job (gap45, S=64, 90 trials, cloud x86 shared with M2): learning fully OFF vs ON differs by only ~0-10% wall
(4.65/5.18 and 4.93/4.50 s, noise from 3 jobs on 4 cores). So the dw + weight write is NOT the dominant cost. The earlier "~10 of 12 µs is
learning" lumped in the input sum (600 × 25 every tick) and the per-tick trace updates (xbar, e). Consequence: a thrum that only gates the
dw step can save at most ~10%, so N6's ≥20% cost clause will likely FAIL for every row. The rule stays as registered.
What WOULD pay on cost: the Queen also owning the traces' timing (E3-style closed form between thrum ticks) or a sparse input sum (M1: sparse
is ~25% faster below 40% activity). Those go in a later grid. N6 still answers the learning question: does an as-needed thrum keep RG's learning?
