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
