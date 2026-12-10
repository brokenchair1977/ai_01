# The RAM digital neuron: derivation v0 (iPad session, 12-10)

Brian's directive: the iPad session owns the single RAM digital neuron. It takes what the biology mimicry taught (CELL_EVO S1–S7) and
perfects it as a machine-native integer unit. This file is step 1, "derive": what each part of the CURRENT neuron (genome.npz,
E0 law) does and why, read off its own numbers. Each claim ends in a testable prediction, so the benches can prove it wrong.

## 0. What the neuron is, in bytes
Two kinds of unit share one law:
- **Layer unit** (600 of them; 586 alive): `v` charge, `dth` own threshold offset, `h` plateau. 3 × i32. Inputs are fixed claws (11 excitatory, 5 inhibitory).
- **Output unit** (1), with 600 **contacts**: per contact `w, xbar, e` (3 × i32 = 12 bytes); per unit `v, a, ybar, c`.
The learning law lives on the contacts: 16 θ terms + 4 φ terms, one rate η.

## 1. Time constants (ticks; τ = −1/ln a)
| part | gene | value | τ | meaning |
|---|---|---|---|---|
| layer charge | akc | .937 | 15 | a layer unit integrates ~15 ticks of input |
| contact trace xbar | ax | .938 | 16 | "this contact's layer unit fired recently" |
| plateau h | ap | .95 | **19.5** | how long a unit holds "I fired" through silence |
| output slow rate c | ac | .997 | **322** | the output's long-run activity (a sliding reference) |
| output charge, fatigue, ybar, e | av, aa, ay, ae | ~.02 | <1 | effectively instantaneous: the output is a coincidence detector, not an integrator |

**Prediction P1 (plateau):** gap45 asks the layer to bridge a 45-tick silence with τ_h = 19.5, so h has fallen to e^(−45/19.5) ≈ 10%
by the food. A longer ap (.98 → τ 49) should raise gap45 NEG. If it costs the other rows, the reason should be persistent units
blurring the cue identity (interference). The N1 grid tests this; the prediction is written here before the result.

## 2. The learning law, grouped by job (θ in units of 1.0; η = 9.5e-5)
| group | terms | θ | job |
|---|---|---|---|
| Hebbian coincidence | xbar·s, xbar·ybar | +1.84, +2.85 | contact was active when the output fired → strengthen |
| food-gated (3-factor) | m·xbar, m·e | +3.89, +2.25 | contact was active when food came → strengthen (the actual learning) |
| sliding threshold (BCM-like) | xbar·c, xbar·c² | −3.98, −3.93 | if the output has been busy for ~300 ticks, active contacts weaken: stops runaway |
| weight terms | w, m·w | **+.437**, **−3.82** | w grows on every tick, and shrinks only under food |
| biases | x, xbar, s, ybar, m, e, x·ybar, m·ybar | .69, .45, .19, .78, −1.32, −2.88, −.25, −1.23 | mostly cancel; candidates for pruning |
| eligibility e (φ) | xbar·s, x·ybar, xbar·ybar, x | +1.28, −3.19, +1.55, +1.10 | a fast tag; with ae≈.02 it is nearly the instantaneous pre/post product |

**Derived (agrees with Aster/Codex's drift diagnosis):** the weight terms balance at food duty .437/3.82 = 11.4%. Below that, every
contact grows without bound (until the clamp), which is the POS-world lock-in. TH[7] = 0 removes the growth term. A machine-native
reading: a neuron should not grow its weights with nothing to pay for it, so **weight growth must be event-paid, never per-tick**.

**Prediction P2 (pruning):** the small bias terms (|θ| < .3: s, x·ybar) can be zeroed with no loss beyond noise at S=1024. If true, the law
shrinks from 16 to 14 terms. Bench N2.

**Prediction P3 (event-driven):** since av, aa, ay, ae ≈ .02, the output's per-tick state carries ≈ nothing between ticks. Only xbar (τ 16),
c (τ 322) and h (τ 19.5) carry memory. So the contact update could run only on ticks where its layer unit fired or food is present,
with closed-form decay catch-up for xbar, and lose nothing. That's the E1 lazy form. Bench N3: hash-different, function-equal within ±.02.

## 3. What a machine-native neuron changes (proposals, each needing a bench)
1. Weight growth is paid by events (TH[7] = 0 or w·s instead of w). Bench vs the drift fix bench.
2. Plateau decay becomes a shift (h −= h >> k), with k chosen from P1's result: an integer-native time constant, no multiply.
3. The sliding reference c becomes the unit's own activity counter (an event counter with shift decay), matching the energy ledger.
4. Contacts update on events only (P3).
Rule for all: integer state, counter rng, a new hash for every change, and the harness carries the old and new hashes.
