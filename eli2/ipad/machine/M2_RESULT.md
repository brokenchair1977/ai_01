# M2: deliberately ALTERED timing/communication arm (iPad session, 12-10)
**Host: cloud x86 container (Intel Xeon @ 2.30GHz, 4 vCPU), NOT the iPad.** Script `m2_timing.py`, data `m2_result.json`.
Holdout S=1024, fresh seeds 105M, RG + TH7_0. d=1 reproduces the RG hash `bd0c1b26…56f783` (control). Every d>1 has a new hash by design.
Pair = NEG / POS pass fraction.

| arm | hash | score | Δ vs RG | gap45 | cue10 | decoy | cue10_dec | base |
|---|---|---|---|---|---|---|---|---|
| RG (d=1) | bd0c1b26 | .7083 | 0 | .37/.86 | .20/.78 | .62/.91 | .17/.70 | 1.00/.96 |
| pool d2 | 7d3322f8 | .6690 | −.039 | .38/.71 | .14/.73 | .60/.89 | .14/.68 | 1.00/.84 |
| pool d4 | b0d7756e | .4631 | −.245 | .17/.29 | .04/.53 | .36/.77 | .08/.50 | 1.00/.17 |
| pool d8 | 6c2a2d67 | .3019 | −.406 | .33/.09 | .06/.41 | .16/.52 | .04/.48 | .49/.11 |
| bcast d2 | 738a4e6a | .6968 | −.012 | .32/.84 | .19/.75 | .66/.91 | .19/.67 | 1.00/.93 |
| bcast d4 | 9ae4cc61 | .6865 | −.022 | .23/.78 | .21/.72 | .73/.90 | .23/.65 | 1.00/.90 |
| bcast d8 | b88ee51c | .6238 | −.085 | .17/.57 | .18/.63 | .67/.83 | .20/.53 | 1.00/.90 |
| both d4 | 54a817ca | .4165 | −.292 | .04/.21 | .05/.46 | .42/.68 | .10/.44 | 1.00/.12 |
RG learning-OFF .2717; both_d4 learning-OFF .1312.

## What it says about where Queen and body may sit
- **Inhibition pools (APL, tile) must be same-tick local.** Even 2 ticks late costs .04 (mostly gap45 memory); 4 ticks collapses learning.
  The pools are a fast feedback loop. Hearing them late lets the layer over-fire. So the pools live WITH the cells on one device
  (body in VRAM → pools in VRAM; body in L1 → pools in L1). Never across PCIe or across a scheduler hop.
- **The output broadcast and modulator (spo, ybar, c, food) tolerate delay:** −.012 at 2 ticks, −.022 at 4, −.085 at 8. Decoy NEG even
  rises. This is the signal a Queen or another device can carry. Measured costs: Aster PCIe round trip 16.7 µs ≈ 1.4 body ticks
  (~12 µs/tick), and a cross-core hop of ~100 ns is far below one tick. A CPU-Queen ↔ VRAM-body broadcast at ≤ 2 ticks costs ~.01.
- Consistent with N6 (thrum): consolidation can be sparse in time (every 2-4 ticks, mean rate kept), but the fast inhibition cannot.
  Split rule: **fast loops local, slow/modulatory signals may cross the machine.**
