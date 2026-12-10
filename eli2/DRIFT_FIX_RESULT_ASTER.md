# Weight drift: fix bench, Aster 12-10 (bench_drift/fix_bench.py, grid fixed in advance, 16 worlds)
RET = the margin at blocks 30-40 → 390-400 on one unchanging world. Frozen = plasticity off after block 40.
(c) = after the 400-block life the world's meaning changes; the old organism is compared with a newborn over 20 blocks (mean margin, t = blocks to first d≥1). Old-frozen = the old organism with learning off (it must fail).

| variant | NEG RET | POS RET | POS w mean | (c) NEG old / newborn | (c) POS old / newborn | old-frozen NEG/POS |
|---|---|---|---|---|---|---|
| base | 5.70→5.48 | 5.75→**4.36** | **.115** | 3.52 / 5.05 | **−0.08 (t 7.9)** / 5.15 | −1.81 / .59 |
| TH[7]=0 | 5.42→5.22 | 6.15→5.92 | .015 | 4.65 / 4.92 | 4.69 / 5.22 | −1.52 / −.25 |
| leak 1e-5 | 5.68→5.43 | 5.87→4.76 | .093 | 4.21 / 5.03 | 0.00 / 5.17 | −1.81 / .47 |
| leak 1e-4 | 5.13→4.93 | 6.27→6.18 | .011 | 4.64 / 4.78 | 5.20 / 5.09 | −1.37 / −.37 |
| scale cap 2× | 5.70→5.48 | 5.75→5.73 | .036 | 3.52 / 5.05 | 2.32 / 5.15 | −1.81 / .09 |
| scale cap 3× | 5.70→5.48 | 5.75→5.39 | .055 | 3.52 / 5.05 | 0.94 / 5.15 | −1.81 / .26 |

- **The drift is worse than it looked.** After 400 blocks on one POS world, the base organism can no longer learn a new contingency (−0.08 vs a newborn's 5.15). That is lock-in. The live runtime hid it, because its world reshuffles every 20 blocks.
- **TH[7] = 0 removes it.** POS weights stay at .015. The old organism learns nearly as well as a newborn. Frozen copies fail, so this is not stability by freezing.
- **Holdout v1, S=1024 (NEG/POS):**

| condition | base | TH[7] = 0 |
|---|---|---|
| gap45 | .098 / .52 | .074 / .648 |
| cue10 | .213 / .756 | .205 / .760 |
| decoy | .684 / .916 | .674 / .908 |
| burst | .977 / .945 | .975 / .945 |
| cue10_dec | .236 / .682 | .225 / .660 |
| base | 1 / .975 | 1 / .965 |

  So it holds, with gap45 POS up. A leak of 1e-4 also works, but it costs early NEG margin (5.13).
- **Causal check:** this matches Codex's sign-change estimate. TH[7] (+.437·w on every tick) is outweighed by TH[14] (−3.82·food·w) only above 11.44% food duty. Worlds where only the decoy is fed (POS) sit at about 7.6% duty, below that, and those are the ones that drift.
- **Proposed for v0.4:** TH[7] = 0 as the law change. Before ratifying: a matched-food-duty control (Codex), and a short evolution polish once an ELI2 evolver exists.
