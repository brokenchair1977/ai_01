# DCR rung 3 on the iPad third body: memory keeping in the CONTACT: RESULT (12-11)
**Host: cloud x86 container (Intel Xeon @ 2.10GHz, 4 vCPU), NOT the iPad.** Frozen grid (DCR3_IPAD_PREREG.md, dcr3_run.py), setup sha256
2f014dabf0c0f1683ef34ddf4c15446e0422882710e119078b4c839f1dd06880; phase-2 json sha256 3641343416794288f86657dff96d81337c13fe0945218c5b2e656de6e62482bd (gz here).

## Phase 1 (S=64, seeds 124M; SE ~.03-.05): screen
| row | D0 | D1000 | mean depth |
|---|---|---|---|
| activity (ref) | +.172 | −.031 | |
| act_off_delay (ceiling) | +.172 | +.191 | |
| M1 latch LP 1 / 8 / 64, ungated | −.085 / +.140 / +.111 | +.015 / −.032 / +.058 | |
| M1 latch LP 1 / 8 / 64, activity gate | −.282 / +.052 / +.208 | −.240 / +.086 / −.007 | |
| M2 cascade K 4 / 8 / 16 / 64, ungated | +.005 / −.019 / −.027 / −.033 | +.023 / −.010 / +.009 / +.110 | 3.9-3.97 / 3.03 |
| M2 cascade K 4 / 8 / 16 / 64, activity | +.006 / −.009 / +.001 / −.109 | +.030 / +.048 / −.001 / +.002 | 2.96-3.97 |
Only M1_LP64_act met D0 ≥ activity − .03 → the single pick.

## Phase 2 (S=256, fresh seeds 125M)
| arm | updates | open tr / dl | BIRTH | D0 | D200 | D1000 (pre-flush) | ret1000 | flush max | resid |
|---|---|---|---|---|---|---|---|---|---|
| none | 30.56M | 60000 / 60000 | −.030 | +.139±.014 | −.026 | +.023±.018 | −.116 | 0 | 0 |
| activity | 23.06M | 11145 / 16939 | −.030 | +.186±.015 | −.063 | +.016±.022 | −.169 | 0 | 0 |
| act_off_delay | 7.18M | 11145 / 0 | −.030 | +.186±.015 | +.203 | +.212±.015 | +.026 | 0 | 0 |
| off | 0 | 0 / 0 | −.030 | −.040 | −.035 | −.037 | +.003 | 0 | 0 |
| M1_LP64_act | 22.93M | 11098 / 16947 | −.030 | +.153±.016 | −.041 | −.023±.023 | −.176 | 0 | 0 |
| M1_LP64_act_yoked | 22.93M | 32537 / 60730 | −.030 | +.051±.015 | −.002 | +.014±.020 | −.037 | 60 | 0 |
Yoked after flush +.022±.021. Per-world totals exact (residual 0).

## Verdict: FAIL (as predicted after phase 1)
- M1_LP64_act: D0 +.153 < activity − .03 = .156 (miss by .003); D0 ≫ its exact twin (+.153 vs +.051: body timing wins again, third
  rung running); D1000 −.023 ≪ ceiling − .03 = .182. **Retention fails completely.**
- **Cascade (M2) freezes learning at every K:** pushes in this body are mostly one-signed (steady depression), so depth saturates
  (3-3.97 of 4) before anything is learned.
- **Latch (M1) has no working rate:** strong enough to hold → blocks learning (LP 1: D0 −.28); weak enough to learn → background erases it
  (LP 64). A basin crossing that learning can make, background drift can make too.

## Lesson → next derivation (rung 4)
Biology's switches (CaMKII, PKMζ) flip only on a strong COINCIDENT event (calcium burst = pre AND post AND modulator), never on
accumulated drift. Both laws here integrate drift. Rung 4 should make the slow state change only on coincidence: e.g. the latch basin
can flip only on a tick where pre spike, output spike and the eligibility trace all agree; drift between flips is pulled back. Also: the
cascade must count only coincident-sign events, not the always-on depression. To be derived, then pre-registered.
Slow-layer write rates (chat 14 / SSD question): dcr3_slowlog (verified replay), appended below when done.

## Slow-layer change rates (chat 14 / SSD question): verified replay, 0 mismatches vs the frozen run on both phases
Per episode (60 ticks), summed over 1200 output contacts. Train / delay.
| arm | M1 latch basin flips / ep | M2 depth changes / ep |
|---|---|---|
| M1_LP1 none / act | 0.74 / 0.22 ; 0.27 / 0.006 | |
| M1_LP8 none / act | 4.42 / 23.2 ; 1.77 / 34.9 | |
| M1_LP64 none / act | 7.45 / 30.4 ; 5.64 / 39.4 | |
| M1_LP64_act (phase 2, 256 worlds) / its yoked twin | 5.65 / 39.3 ; 4.46 / 28.6 | |
| M2_K4 none / act | | 85.8 / 16.0 ; 81.9 / 5.6 |
| M2_K8 none / act | | 44.0 / 4.6 ; 43.2 / 1.6 |
| M2_K16 none / act | | 21.8 / 2.4 ; 16.5 / 0.5 |
| M2_K64 none / act | | 3.5 / 1.8 ; 1.7 / 8.1 |
- **The latch's slow bit flips 5-7× MORE often in the background delay than during learning** (LP64_act: 5.6 → 39.4 per episode).
  Direct evidence that the latch integrated drift: the slow layer was being written by background, not by the lesson.
- The cascade writes its slow state mostly in training (depth saturating), then rarely; but it froze learning.
- For the SSD budget: the slow layer here is 1 bit (latch) or 3 bits (depth) per contact, and the measured rates are ≤ ~86
  changes per 60-tick episode per body. A rung-4 capture law should write the slow bit only on a lesson; its flip rate in the delay is
  the direct test (target: delay flips ≪ training flips).
