# N5 gate bench: result (iPad session, 12-10)
Grid fixed in advance (db4b607, `n5_grid.py`). All laws under TH[7]=0. Phase 1: S=256, seeds 103M. Phase 2: S=1024, fresh seeds 104M.
Pre-registered WIN: beat R's score AND keep cue10, decoy and cue10_dec NEG within .05 of E0.

## Phase 2, fresh seeds, S=1024, TH[7]=0 (NEG/POS)
| law | score | gap45 | cue10 | decoy | burst | cue10_dec | base | rule |
|---|---|---|---|---|---|---|---|---|
| E0 | .670 | .078/.625 | .211/.730 | .676/.895 | .982/.963 | .238/.686 | 1/.961 | ref |
| R | .701 | .387/.865 | .152/.715 | .646/.885 | .973/.936 | .197/.684 | 1/.975 | FAIL: cue10 −.059 |
| **RG = R + learning gate gl 1.0** | **.707** | .387/.826 | .184/.730 | .668/.898 | .975/.957 | .225/.688 | 1/.951 | **PASS** (worst −.027) |
| R + gl 2.0 | .706 | .424/.785 | .201/.729 | .627/.893 | .977/.961 | .240/.721 | 1/.918 | pass at the edge (decoy −.049), base POS −.04 |
| R + gl 0.5 | .703 | .379/.844 | .180/.715 | .648/.893 | .971/.945 | .211/.691 | 1/.957 | pass (decoy −.028) |
| learning OFF (all) | .275 | .002 NEG | 0 | .002 | 0 | 0 | .047 | |

## Reading
1. **The learning gate is the first CLEAN WIN.** RG keeps R's memory (gap45 NEG .387, the same as R) and buys back the discrimination
   cost: cue10 NEG .152 → .184, decoy .646 → .668, cue10_dec .197 → .225, all within .03 of E0. Cost: gap45 POS −.04 and base POS −.01
   vs R. Every NEG row is at E0 level or better, and gap45 NEG is 5× E0.
2. **Why it works (derived):** a unit held by h stays ELIGIBLE, so the food that arrives 45 ticks later credits the contacts of the units
   that really saw the cue, not those that happen to be active near food (the decoy window). It sharpens credit assignment without
   changing what fires. The rhythm/persistence-as-GATE rule holds when the gate is on LEARNING.
3. **Push is still needed for memory.** With no push (gpl 0), the gates alone give gap45 NEG ≤ .21: eligibility cannot replace activity
   that reaches the output. Brian's rule refines to: persistence pushes a little (stays up), and gates learning (credit).
4. **The output gate fails.** Held units driving their output contact make the output fire for every later input (go 1: burst NEG .52, decoy .26).
5. **The learning-off rows are identical across gl**, as derived: gl acts only through learning.

## Candidate (supersedes R)
**RG = gpl 98304, ap 65208, kih 49152, rst 32768, gl 65536 (Q16), TH[7]=0.** Tick changes vs E0: input-reset (2 lines) and, in step 7,
`xb_learn = xbar[k] + mulR16(gl, h[k])` used in e and dw (xbar itself is unchanged).
Hash, world 1, 10 trials: `bd0c1b2611ee1b25dc51b36d29dc25a68b5e5d20e989f57486c40e19c356f783` (N4_HASHES.txt).
