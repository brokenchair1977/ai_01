# DCR rung 2 on the iPad third body: gates that close in background (12-11)
**Host: cloud x86 container, NOT the iPad.** Frozen at 65832bd (prereg DCR2_IPAD_PREREG.md). Setup sha256
02cbb6e1a10f6121225adb438bf8975daa4abf0de376f3284702e3b07ca2a2bf. 256 fresh worlds, seeds 123M. Results dcr2_ipad_result.json.gz.

| arm | updates | open tr / dl | BIRTH | D0 | D200 | D1000 (pre-flush) | ret1000 | flush max | resid |
|---|---|---|---|---|---|---|---|---|---|
| activity | 23.05M | 11143 / 16943 | +.005 | +.167±.015 | −.025 | +.009 | −.158±.028 | 0 | 0 |
| act_off_delay (ceiling) | 7.18M | 11143 / 0 | +.005 | +.167±.015 | +.193 | +.194±.015 | +.027±.008 | 0 | 0 |
| abs c=1643 | 19.60M | 7471 / 12720 | +.005 | +.100±.014 | −.031 | −.013 | −.113±.027 | 0 | 0 |
| abs_yoked | 19.60M | 28894 / 52506 | +.005 | +.011±.013 | −.026 | +.008 | −.002±.024 | 92 | 0 |
| aff running-avg | 25.81M | 25751 / 23797 | +.005 | +.106±.015 | +.003 | −.009 | −.115±.026 | 0 | 0 |
| aff_yoked | 25.81M | 46867 / 56798 | +.005 | +.074±.014 | +.066 | −.014 | −.087±.024 | 122 | 0 |
| cnt2 | 11.55M | 15624 / 5317 | +.005 | +.015±.013 | −.017 | −.036 | −.051±.027 | 0 | 0 |
| cnt2_yoked | 11.55M | 29307 / 23973 | +.005 | +.016±.013 | −.029 | +.002 | −.014±.025 | 107 | 0 |
| cnt3 | 4.95M | 9299 / 796 | +.005 | −.036±.012 | +.005 | −.021 | +.014±.024 | 0 | 0 |
| cnt3_yoked | 4.95M | 18702 / 3870 | +.005 | −.024±.012 | −.002 | −.059 | −.035±.023 | 51 | 0 |
| off | 0 | 0 / 0 | +.005 | −.010 | +.004 | +.007 | +.017±.009 | 0 | 0 |
Yoked after flush: abs +.008, aff −.002, cnt2 −.003, cnt3 −.057. Per-world totals exact for every twin (residual 0).

## Check (delay open ≤ 10% of train AND D0 ≥ yoked AND ret1000 ≥ ceiling − .03 = −.003): NO GATE PASSES
- abs: open clause FAILS (delay > train, as calibrated); D0 ≫ yoked (+.100 vs +.011: timing helps); retention FAILS.
- aff: open FAILS; D0 > yoked; retention FAILS.
- cnt2: open FAILS (34%); D0 = yoked; retention FAILS.
- **cnt3: open PASSES (8.6%), retention "passes" (+.014), but it LEARNS NOTHING (D0 −.036, ≤ its twin).** A gate that closes in the
  background also closes when the lesson happens. In this world the lesson is the consequence window (t25-34: NO input; preserve vs erase
  of the layer's own state), so an input-driven gate is shut exactly then.
- Activity replicates DCR v0 on fresh seeds (D0 +.167, erased by the delay); the ceiling keeps it (+.194).

## Meaning
Timing by the body's own burst (abs, activity) still beats random timing at equal count, again. But no content-free GATE both learns
and protects: what makes a moment worth learning (the layer's own state after a consequence) looks the same to a gate as background
activity. Protection has to live in the CONTACT (memory-keeping derivation M1 bistable / M2 cascade), not only in the gate.
