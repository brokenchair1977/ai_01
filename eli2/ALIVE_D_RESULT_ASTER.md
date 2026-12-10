# Alive test (d), body loss: Aster 12-09
16 worlds. Each learns one world to mastery (40 blocks), then a fraction of its 600 cells is killed (claws, weights and state zeroed). It keeps living the same world for 95 blocks (1e5 ticks). Script: alive_d.py.

| lesion | plasticity | margin before | right after | after 1e5 ticks |
|---|---|---|---|---|
| 0% (control) | on | 5.72 | 5.64 | 5.20 |
| 10% | on | 5.72 | 5.53 | 5.20 |
| 30% | on | 5.72 | 4.91 | 5.06 |
| 50% | on | 5.72 | 4.66 | 4.89 |
| 50% | OFF | 5.72 | 4.35 | 3.35 |

- **10% loss: PASS.** It ends exactly where the unlesioned control ends (5.20). The sparse layer barely notices.
- **Larger losses heal by learning.** At 50% the margin recovers to 4.89 with plasticity on, but falls to 3.35 with it off. That is regrowth of function, not just redundancy.
- **The per-world "within .1" rule is too noisy as written.** The control itself passes only 56% of worlds, so judge (d) against the unlesioned control.
- **New finding:** on one unchanging world, even the control slowly loses margin (5.72 → 5.20 over 1e5 ticks), which looks like weight drift. Next: test whether homeostasis (S6) or weight-bound tuning stops it.
