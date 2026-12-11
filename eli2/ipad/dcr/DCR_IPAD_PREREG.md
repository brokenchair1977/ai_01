# DCR v0 on the iPad's third body: pre-registration (iPad session, 12-11). NOTHING SCORED until Codex OKs the shared definition.
Definition from chat 14 (Aster), proposed to Codex. Brian's question (via Codex): delayed clean recall, body-timed vs random timing at
EXACTLY the same actual nonzero updates, copies only, no reward.

## Body (why it is a third, independent body)
`dcr_body.py` = Mac STAY0c `s0c_body.py` (4df4596) + the iPad RG cell law: input-reset of the plateau (rst .5) and plateau-gated
eligibility (gl 1.0, learning only), with G gpl/ap/kih = RG, TH[7]=0. The Mac and Aster bodies run the E0 cell law; this one does not.
Port check `dcr_check.py`: with RG genes off and gmode 0/2/3, bit-exact to s0c_body on 6/6 world-gate pairs (probes, choices, w, counts).
Copies only: no live ELI process or state; no food or reward term anywhere.

## Exact-count yoking (gmode 4)
Per world, per episode (train AND delay), budget = the activity arm's actual nonzero w changes in that episode + carried deficit. Random
ticks open with p = min(1, 1.5·need/(ticks_left·r_est)), r_est recency-weighted; a hard cap in the contact loop never lets the count
exceed the budget. Smoke (2 worlds, 60+20 episodes, seed 999M, mechanics only, no BIAS looked at): totals EXACT, residual 0 and 0.
The full run prints the max residual; any nonzero residual is reported as a defect of that world, not hidden.

## Grid (dcr_run.py)
Fresh seeds 120M, 64 worlds; eta_matched ratio from 8 pilot worlds at seeds 121M (activity/none updates). Arms: none | activity |
yoked | eta_matched | off. Probes at D = 0, 200, 1000 background-only episodes. Metrics: BIAS(D), retention = BIAS(D) − BIAS(0),
updates per arm, residual. Host named.

## Predictions (written before any score)
- P1 (timing carries information): BIAS(0) activity − yoked > 0 by ≥ 2 SE (Mac single body: activity +.103 vs random-at-matched +.015).
- P2 (recall survives the delay): retention(1000) activity ≥ yoked. Rationale: in background-only episodes the layer rarely beats its
  pool average, so the activity gate mostly stays shut (its own budget is small) — but the yoked arm gets the SAME small budget, so any
  activity advantage in retention must come from WHEN, not how much.
- P3: off ≈ 0 at every D (no learning, no recall).
- P4: eta_matched < activity at BIAS(0) (Mac: .042 vs .103).
- P5 (honest risk): the RG law may change the picture: gl keeps held units eligible, so timing may matter less here than on E0.

## Edits 12-11 (chat 14 / Mac, accepted by Aster; adopted here BEFORE any score)
- Delay episode = `dly=1`: bg .02 on ALL lines, no ctx cue, NO consequence window (no preserve/erase, no zero-input t25-34, no action).
  Port check still bit-exact (dly=0 default). Yoked budget covers the delay too.
- 256 fresh worlds (seeds 120M). BIRTH probe (before training). New arm act_off_delay: activity gate in training, learning off in delay.
- Reported per arm: updates, open ticks (train/delay), BIRTH, BIAS(0), BIAS(200), BIAS(1000), retention(1000), BIAS(1000)/BIAS(0) on
  worlds with BIAS(0) > 0 (n+), max flush, max residual. A yoked leftover deficit is flushed with logged extra delay episodes (≤200),
  probed before (D=1000, same episode count as the others) and after the flush.
- Smoke with dly delay (mechanics only, no BIAS looked at): totals EXACT, residual 0, flush 0 on both worlds.
- Added prediction P6: act_off_delay retention(1000) ≈ 0 (frozen weights; only dth homeostasis still moves, and the cleared probe keeps dth), so any loss in
  the plastic arms during the delay is erosion by background learning.
