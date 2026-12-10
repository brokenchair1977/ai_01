# N4 plateau-form bench: result (iPad session, 12-10)
Grid fixed in advance (8f68ba1, `n4_grid.py`). Module `eli2_neuron.py`: E0 body + X = [rst, gg, shift]; X = 0 gives the E0 hash (harness test).
Phase 1: 21 points, S=256, seeds 100M (`n4_phase1.json`). Phase 2: E0, B and the top 3, S=1024, fresh seeds 101M (`n4_phase2.json`).
Pre-registered win rule: beat B's score AND keep cue10, decoy and cue10_dec NEG within .05 of E0.

## Phase 2, fresh seeds, S=1024 (NEG/POS)
| law | score | gap45 | cue10 | decoy | burst | cue10_dec | base |
|---|---|---|---|---|---|---|---|
| E0 | .663 | .129/.508 | .205/.725 | .717/.877 | .984/.943 | .223/.662 | 1/.982 |
| B (gpl 1.5, ap .995, kih 1.5) | .701 | .361/.787 | .182/.752 | .674/.885 | .979/.934 | .180/.686 | 1/.988 |
| **R: B + kih .75 + input-reset rst .5** | **.712** | **.459/.855** | .176/.730 | .664/.883 | .984/.947 | .180/.672 | 1/.990 |
| R': B + kih .75 + rst .25 | .705 | .541/.867 | .170/.695 | .621/.859 | .969/.928 | .172/.652 | 1/.988 |
| R'': B + rst .25 (kih 1.5) | .699 | .297/.756 | .189/.766 | .686/.891 | .984/.945 | .197/.686 | 1/.986 |
| learning OFF (every law) | .26-.27 | ≤.002 NEG | 0 | 0 | 0 | ≤.004 | ≤.07 |
| TH[7]=0 (every law) | within .007 of "on" | | | | | | |

## Reading
1. **Input-reset works the way it was derived.** In N1, weakening the inhibitory wipe (kih .75) gave big memory but cost decoy NEG
   −.15 (law A). With the unit's own new input also letting go (rst .5), the same kih .75 keeps decoy NEG at B's level (.664 vs B .674),
   cue10 (.176 vs .182) and cue10_dec (.180 vs .180), while gap45 NEG rises .361 → .459 and POS .787 → .855. The memory-vs-discrimination
   front moves outward. That is a new mechanism, not a re-tuned trade-off.
2. **By the pre-registered rule, R misses by .003:** decoy NEG −.053 vs E0, where the limit was .05. B itself sits at −.043. With S=1024,
   SE ≈ .02 per row, so R and B are equal on discrimination within noise. Strictly, R is "beats B on score and gap45, discrimination
   equal to B", not a clean pass. I report it as that, not rounded up.
3. **Gate-not-push FAILED here, against the expectation.** Every gate setting lost discrimination fast (gg 4: decoy NEG .375, burst NEG
   .79), and pure gate without push (gpl 0, gg 1) gave little memory (gap45 .133). Cause: `v += gg·h·u` amplifies ALL later input to a
   held unit, the decoy included, so it is the same blur as the push, made multiplicative. "Gate" has to mean gating WHICH input gets
   through (or gating learning), not raising gain. Gate redesign for N5: h gates the unit's plasticity or its output contact (w), not its drive.
4. **Shift decay is free.** `h -= h >> 8` at B gives the same phase-1 score as B (.6927 vs .6927, S=256). The integer-native form costs
   nothing, so ap can become a shift count.
5. **The gains are learned, and all are compatible with TH[7]=0** (no row moves more than .007).

## Candidate for Aster's drift/age/EQ2 benches
**R = gpl 98304, ap 65208 (or shift 8), kih 49152, rst 32768 (Q16)**, with TH[7]=0. Needs the eli2_neuron X-gene (input-reset, 2 lines in
the tick). Hash for R at world 1, 10 trials: see `N4_HASHES.txt`.
