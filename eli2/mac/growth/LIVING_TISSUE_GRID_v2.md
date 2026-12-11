# LIVING TISSUE GRID v2 (FROZEN 12-11, Mac; iPad OK on conditions: picked on smoke seeds only, frozen before the full run, all arms/lesions/PASS kept, finite pool)
v1 grid: eli2/ipad/growth/LIVING_TISSUE_GRID.md. Everything there stands EXCEPT the two changes below. Code: tis_body.py + growth_run.py (BASE line).

## Why v2 (smoke seed 999M, 2 worlds; l3_smoke.py; logs in the Mac ledger)
1. v1 L3 eligibility (elg: pre AND output cell spiked in t<25) almost never fires on sparse wiring: output cells don't spike with 5-16% of
   contacts. Max store stayed = s0 = 8, max return count 0-1, ~24k sprouts/24k prunes per 1000 eps, erases at chance. Changing L5 alone did nothing.
2. With the target-acted eligibility below, a held store (th 32/50) still rarely stabilises; a return COUNT does.

## Changes
- L3 eligibility (gr[13]=1): a live contact onto the CHOSEN output whose pre cell spiked in t<25 (the target that acted returns factor to the
  axons active when it acted; neurotrophic theory). PRES: preserved episodes only. COIN: every world episode; an erase costs those contacts 2.
- L5 stabilise (gr[12]=1): after R = 10 trophic RETURNS in total (tag and capture), no held-store requirement.
- Pool P = 24 finite (unchanged). k_sp, s0, u, cap, L6 unchanged. All arms, lesions and PASS rules unchanged.
- Seeds: phase 1 S=32 seeds 140M (new: the v1 seeds 138M were already run); phase 2 S=256 seeds 141M.

## Smoke that picked R (seeds 999M; NOT evidence)
| arm | D0 | D1000 | D10000 | flip | live/stable at D0 |
| PRES elig1 ret10 | +.50 | +.50 | +.50 | +.50 | 118/69 |
| COIN elig1 ret10 | +.50 | +.50 | +.50 | +.50 | 120/71 |
| PRES elig1 ret20/40 | +.50 | +.50/+.45 | +.50 | +.28/+.25 | 82/24, 74/12 |
| PRES elig1 th32/n50 (v1 L5) | +.42 | +.25 | +.05 | +.50 | 139/2 |
| PRES elig1 th16/n10 | +.50 | +.30 | +.40 | +.15 | 73/8 |
| v1 eligibility, any L5 | +.05-.10 | -.05 | -.20/-.25 | ~0 | 194/0 |
RAM at D0: ~120 live contacts x 8 B ~ 1 KB per world memory.

## Run
cd eli2/mac/growth; NPROC=14 python growth_run.py full   (S=32, seed 140M); phase 2: S=256 SEED=141000000.
