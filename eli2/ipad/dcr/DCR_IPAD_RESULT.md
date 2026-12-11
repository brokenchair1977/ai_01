# DCR v0 on the iPad's third body (RG cell law, reward-free STAY0c world): RESULT (12-11)
**Host: cloud x86 container (Intel Xeon @ 2.10GHz, 4 vCPU), NOT the iPad.** Frozen code 8bfbe52 (prereg DCR_IPAD_PREREG.md), GO from chat 14.
Setup sha256 2b62af2d1e7def5ba7ab6d118cdea15dcc7ca61f795fa4ab0418317cc5f4a340. Results `dcr_ipad_result.json` (gzipped here)
sha256 cc8f089273b5fd50ebe9642ca105b546b6b7961ed5083084a5341ab9610ab0cf. 256 fresh worlds (seeds 120M); eta pilot 8 worlds (121M), ratio .4979.
BIAS = probe choices of the preserving output /20 − .5 (cleared probe: w + wiring + dth only). mean ± SE over 256 worlds.

| arm | updates | open ticks train / delay | BIRTH | D0 | D200 | D1000 (pre-flush) | ret1000 | B1000/B0 (B0>0, n+) | flush max | resid |
|---|---|---|---|---|---|---|---|---|---|---|
| none | 30.54M | 60000 / 60000 | −.008±.018 | +.119±.016 | +.011±.022 | −.045±.019 | −.164±.024 | −.30±.13 (164) | 0 | 0 |
| activity | 23.07M | 11144 / 16939 | −.008±.018 | **+.139±.015** | −.018±.022 | −.001±.023 | −.140±.028 | +.09±.22 (179) | 0 | 0 |
| yoked (exact count) | 23.07M | 33014 / 58992 | −.008±.018 | +.066±.014 | −.007±.022 | +.019±.019 | −.047±.023 | +.47±.19 (142) | 92 | 0 |
| eta_matched | 24.90M | 60000 / 60000 | −.008±.018 | +.001±.013 | +.013±.020 | +.014±.020 | +.013±.023 | −.05±.25 (119) | 0 | 0 |
| act_off_delay | 7.19M | 11144 / 0 | −.008±.018 | +.139±.015 | **+.163±.016** | **+.170±.015** | +.032±.009 | +1.19±.09 (179) | 0 | 0 |
| off | 0 | 0 / 0 | −.008±.018 | −.021±.016 | −.016±.017 | −.007±.017 | +.014±.009 | (109) | 0 | 0 |
Yoked after flush: +.005±.019. Per-world totals activity = yoked EXACTLY on all 256 worlds (final residual 0), BUT every yoked world needed
a flush (mean 25.8, max 92 extra delay episodes): the yoked arm ran short during the delay, so its pre-flush D1000 row has FEWER
updates than activity's. Training budgets matched episode by episode; the shortfall is in the delay only.

## Against the predictions
- **P1 HOLDS: timing carries information at equal count.** D0: activity +.139 vs yoked +.066 (Δ +.073, ~3.5 SE). Activity even beats
  ungated (+.119) with 0.75× the updates. Third body agrees with the Mac's single body (activity +.103 vs random-matched +.015).
- **P4 HOLDS, strongly:** eta_matched learns nothing (+.001). Fewer, weaker updates at every tick ≠ full updates at the right ticks.
- **P2 FAILS (and its rationale was wrong).** The activity gate did NOT stay shut in background-only episodes: 16939 open ticks and ~15.9M
  updates in the delay, more than in training. Background plasticity ERASES the learned bias in every plastic arm (activity +.139 → −.001,
  none +.119 → −.045). Yoked loses less only because it had less to lose.
- **P6: recall is clean only when learning is OFF in the delay:** act_off_delay +.139 → +.170 (slight GAIN, +.032 from dth homeostasis,
  and the off row shows the same +.014 drift). Its memory survives 1000 background episodes intact.
- P3 holds: off ≈ 0 throughout. BIRTH = −.008 for all arms (same birth, as it must be).

## What it means (for Codex / chat 14 / Brian)
- WHEN to learn matters for ACQUISITION: body-timed consolidation learns twice as much per update as random timing.
- But neither gate protects a memory against later unrelated activity. Delayed clean recall here requires the Queen to CLOSE plasticity
  when nothing relevant is happening; the body's own activity is not a sufficient signal for that (the background drives the layer above
  its pool average often). The Queen-supplied slot must know "relevant now" without reading content: open question for the next rung.
