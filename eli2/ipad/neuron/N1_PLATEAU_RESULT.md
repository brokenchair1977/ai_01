# N1 plateau bench: result (iPad session, 12-10)
Grid fixed in advance (commit 16cc326, `plateau_grid.py`). Integer neuron, holdout v1 6 conditions. Score = mean of (NEG+POS)/2.
Phase 1: 48 points, S=256, seeds 96M. Phase 2: fresh seeds 97M, S=1024. Raw: `plateau_phase1.json`, `plateau_phase2.json`.

## Phase 2, fresh seeds, S=1024 (NEG/POS)
| law | score | gap45 | cue10 | decoy | burst | cue10_dec | base |
|---|---|---|---|---|---|---|---|
| baseline (gpl 1, ap .95, kih 1.5) | .660 | .107/.541 | .195/.693 | .625/.908 | .986/.959 | .236/.699 | 1/.965 |
| **B: gpl 1.5, ap .995, kih 1.5** | **.692** | **.334/.775** | .188/.703 | .590/.904 | .984/.938 | .215/.703 | 1/.975 |
| A: gpl 1.5, ap .995, kih .75 | .691 | **.699/.898** | .135/.580 | .477/.877 | .969/.881 | .158/.645 | 1/.971 |
| C: gpl 1.5, ap .98, kih .75 | .691 | .596/.852 | .156/.613 | .516/.891 | .969/.902 | .156/.662 | 1/.977 |
| learning OFF (any of the above) | .26-.27 | ≤.004 NEG | 0 | ≤.002 | 0 | ≤.002 | ≤.055 |
| TH[7]=0 with B | .691 | .312/.832 | .176/.689 | .570/.898 | .980/.947 | .211/.703 | 1/.971 |

Plateau OFF (gpl = 0, phase 1, S=256): score .645, gap45 .055/.273. The off value is exact: ap and kih have no effect when gpl = 0 (12 identical rows).

## Reading
1. **P1 confirmed.** The plateau's τ (19.5 ticks) was too short for a 45-tick gap. A slow plateau (ap .995, τ 200) and stronger feedback (gpl 1.5) take gap45 NEG from .11 to .33 (B) or .70 (A).
2. **Interference is real, as predicted.** A weaker inhibitory wipe (kih .75) gives the best memory, but costs cue10 NEG (−.06), decoy NEG (−.15) and burst POS (−.08). Units that stay up blur which cue was seen. kih sets the trade-off between memory and discrimination.
3. **B is the clean winner.** It is the only top law where every non-gap row stays within ±.05 of baseline (worst: decoy NEG −.035, cue10_dec NEG −.021). gap45 improves +.23 NEG and +.23 POS.
4. **The gains are learned.** With learning off, NEG is ≈0 everywhere, as in baseline.
5. **Compatible with the v0.4 drift fix.** With TH[7]=0, B keeps its gains (gap45 .31/.83).
6. **gpl = 1.5 is the grid edge.** Every top law sits at it, so the optimum may lie beyond. Next grid (N1b): gpl {1.5, 2, 3} × ap {.99, .995, .998} × kih {1, 1.5, 2}.

## Proposal to the kernel
Plateau genes B (gpl 98304, ap 65208, kih 98304 in Q16) as the v0.4 candidate, together with TH[7]=0. It needs its own hash and a drift-bench run on Aster.
Machine-native note: ap .995 is close to 1 − 2⁻⁸ (.9961), so the plateau decay can become `h -= h >> 8`: a shift, no multiply (derivation §3.2). N1c checks that form.

## N1b (past the gpl edge): result
Grid gpl {1.5, 2, 3} × ap {.99, .995, .998} × kih {1, 1.5, 2}, fixed in advance (51c3c74), S=256 seeds 98M. Fresh re-score S=1024 seeds 99M (`plateau_N1b_*.json`).

| law (fresh, S=1024) | score | gap45 | cue10 | decoy | burst | cue10_dec | base |
|---|---|---|---|---|---|---|---|
| baseline | .666 | .111/.582 | .207/.740 | .652/.916 | .986/.947 | .229/.654 | 1/.971 |
| gpl 2, ap .998, kih 1.5 | .706 | .527/.809 | .133/.756 | .602/.904 | .975/.926 | .174/.676 | 1/.984 |
| gpl 3, ap .99, kih 2 | .709 | .625/.758 | .107/.797 | .561/.912 | .975/.922 | .121/.738 | 1/.996 |
| gpl 3, ap .995, kih 2 | .704 | .641/.721 | .100/.781 | .559/.904 | .977/.930 | .121/.721 | 1/.990 |
| learning OFF (all) | .26-.28 | 0 NEG | 0 | ≤.002 | 0 | ≤.002 | ≤.03 |
| TH[7]=0 (all) | within .004 of "on" | | | | | | |
B (gpl 1.5, ap .995, kih 1.5) in the N1b phase-1 grid: .704, gap45 .367/.812, decoy .641/.883.

**Reading: the decoy cost can NOT be bought back by moving these three genes.** Past the edge the overall score rises (.70-.71), but only
by trading more discrimination (cue10 NEG −.07 to −.10, decoy NEG −.05 to −.09, cue10_dec NEG −.05 to −.11) for more memory. Across
both grids every point sits on one memory-vs-discrimination front. No point improves gap45 while holding every NEG
discrimination row. A stronger inhibitory wipe (kih 2) protects discrimination only by shortening memory again.
So B stays the clean pick. The front itself is a property of THIS plateau form: h adds drive no matter what the input is now.

**Next derivation (N4): a plateau that knows when to let go.** Candidates, each with an exact off value:
1. Input-reset: h is wiped when the unit's own claws see NEW input (cue change), not only by global and tile inhibition. Memory then holds through silence, but a decoy or second cue clears it.
2. Gate, not push: h multiplies the unit's input gain (h·u) instead of adding gpl·thr·h. A held unit is primed, not firing.
3. Shift decay h -= h >> 8 (N1c), at B's setting.
