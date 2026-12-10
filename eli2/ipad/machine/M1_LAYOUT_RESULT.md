# M1 layout bench: result (iPad session, 12-10)
**HOST: cloud x86 container, Intel Xeon @ 2.30 GHz, 4 vCPU, L1d 48 KB/core, L2 2 MB/core, Linux 6.18. NOT the iPad.**
These numbers say nothing about on-device iPad (or M5, or Aster) performance. Rerun `m1_layouts.py` on each host for its own numbers.

## Fingerprint: preserved in all three layouts
Same topology, same integer math (RG + TH[7]=0). Each layout reproduces the RG hash `bd0c1b26…56f783` (world 1, 10 trials), and its
holdout arrays (resp, types, final w) equal the dense layout's on 6 conditions × 4 worlds × 30 trials. Raw: `m1_result.json`.

## Cost, one world, single thread, gap45 (T = 85 ticks/trial, 90 trials), best of 3, input density swept via background rate bg
| bg | dense ns/tick | sparse ns/tick | tile ns/tick | fastest |
|---|---|---|---|---|
| .005 | 12 878 | **9 717** | 23 768 | sparse 1.33× |
| .02 (world default) | 13 160 | **10 573** | 24 137 | sparse 1.24× |
| .05 | 13 222 | **10 111** | 23 649 | sparse 1.31× |
| .1 | 12 974 | **10 231** | 23 633 | sparse 1.27× |
| .2 | 12 640 | **10 715** | 23 735 | sparse 1.18× |
| .4 | 12 386 | 12 203 | 22 804 | ≈ tie |
| .8 | **12 513** | 14 843 | 22 831 | dense 1.19× |

## Reading (this host only)
1. **Crossover: event-driven drive beats dense until ~40% of input lines spike per tick** (the bg .4 tie). The world runs at 2-30%, so sparse wins
   by ~25% there. The gain is capped because drive is the small part of the tick.
2. **The learning step dominates:** ~10 µs of the ~10-13 µs tick is the 600-contact dense learning loop (≈17 ns/contact/tick). It is dense in time because
   per-contact stochastic rounding makes skipping a tick non-bit-exact. **That is the next physical target** (E1 lazy form: a new hash by design).
3. **"One cache line per cell" (tile AoS) is 1.8× SLOWER here.** The whole body (600 × 8 × 8 B = 38 KB) fits in this host's 48 KB L1d, so locality
   buys nothing, and the SoA rows vectorize while AoS does not. A tile layout can only win once the body outgrows L1/L2. Bodies that size were
   not in this bench (topology held fixed).
