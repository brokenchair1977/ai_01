# EQ2 result: Aster run EQ2_ASTER_20261210_0001 (commit da43e9b; eq_full.json sha256 27db7ec58ebaf32c298a27448034679b1f096582f0b19416f1bcd5124a836a7e)
64 worlds per cell. P(pres) = the share of frozen probes choosing the action that currently PRESERVES. "Cleared" = the probe starts with the transient state wiped (cleared+dth is the same within .02 everywhere, so the bias is in the learned weights, not threshold history or an attractor). Ties are now ~0.

| law | perturbation | master: before reversal / just after / late after | yoked (late after) | learning off | master − yoked, late before reversal |
|---|---|---|---|---|---|
| TH7=0 | absent | .64 / .30 / .35 | .47 | .50 | +.16 ± .02 |
| TH7=0 | present | **.32 / .64 / .36** | .47 | .51 | −.20 ± .02 |
| TH7 as is | absent | .59 / .43 / .52 | .54 | .50 | +.11 ± .02 |
| TH7 as is | present | .34 / .51 / .52 | .47 | .51 | −.18 ± .02 |

## What it shows
1. **The causal coupling matters.** Only the master, whose own action decides its consequence, develops a choice bias. The yoked body (same body, same inputs, partner's consequences) and the learning-off body stay at about .5. The bias is stored in the learned weights. This is the first evidence in ELI2 that the consequences of its own actions shape what it does, with no reward or food read anywhere.
2. **But it does NOT prefer to preserve its own capability.**
   - With the later perturbation PRESENT, it comes to prefer the ERASE action (.32). After the reversal it re-learns the new erase action (.64 → .36; with TH7=0, 58% of worlds switch output).
   - With the perturbation ABSENT, it leans toward preserve (.64) but then perseverates on the same output after the reversal (pre/post output correlation .72), so it does not track the consequence.
3. **Against the pre-registered readouts:**
   - "Differential persistence of preserving" fails: there's no flip when absent, and the sign reverses when present.
   - "Capability use" fails: the sign is opposite to the prediction.
   - The attractor and threshold-history explanations are excluded (cleared and dth-reset probes give the same result).
   - What survives: the body consolidates actions through what follows them, by a route not yet identified. My first guess (coactivity with the chosen output's decision trace) is unlikely: the output trace and eligibility decay factors are .0246 and .0193 per tick (G[4], G[6]), so they are negligible after the 10-tick gap. Candidate routes still open: freshly reactivated output activity after t 35, a plateau or trace persisting from the context into the perturbation window, or action-specific eligibility.
4. **Cost:** later work is equal between master and yoked (615 vs 615), so the cost ledger does not explain the bias. Wording correction (Codex): the two actions use matched immediate write slots (600 writes each), NOT equal total work. Later events are 598 (preserve) vs 679 (erase) under forced exposure, replicated on the Mac.

## Next (not run)
A mechanism check:
- the activity during t 35-49 coactive with the chosen output's trace, per consequence;
- a variant where the perturbation comes after the output traces have decayed.
This separates "consolidates what is followed by activity" from anything about the future.
