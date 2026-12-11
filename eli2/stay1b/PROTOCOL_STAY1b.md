# STAY1b (Mac, 12-10) — STAY1 with the 'shrink and sit' escape closed. Frozen before the full run.
STAY1 result (165fe22, results-only sha c9ba627f...): FLOW/YOKED filled all 64 slots and froze after ~4 generations; K shrank to the
clamp floor (rent 16 vs grant 268/body). Reported as a finding (dormancy / spore strategy), not patched.
Change (only): P[16] ECON bits. 1 = RAM rent per SLOT (charged at KMAX). 2 = body size K fixed (daughter keeps the parent's K).
Derivation: slot rent 976 -> the grant alone carries Q/rent = 17.6 bodies, so any population above ~18 must earn.
Small test (s1b_small.py, 2 seeds x 200k):
- ECON 1 (slot rent only): seed 920000 still froze (pop 64, K -> 73, births stop): small bodies are cheap to RUN (run cost is K-scaled)
  and earn enough, so a full arena with no death has no turnover. The next floor, as chat 13 predicted.
- ECON 2 and 3 (fixed K): turnover continues in every seed (pop 22-36, 520-600 births per 200k, K 586).
FULL RUN: ECON=3, seeds 920_000 + 11i (8), H 2M, arms FLOW, YOKED (replays seed i+1), COPYERR0, NOWORLD (H/4). Same decision rule and
analysis as STAY1 (stay1_analyse.py). Pre-registered (with chat 13): turnover (generations), K trajectory, FLOW-vs-YOKED gene divergence;
any dormant equilibrium is reported, not patched. Known limit (s1b_wearcheck.py): in this world income depends on w MAGNITUDE only
(permuting w costs nothing; plasticity with income restores the level), so STAY1b can select a response level, never a memory.
setup sha256 a1239562ff2085ad2c9ad92b2c9af9e80b12ed28282ae8e3e158244c9a528af3 (v1.0.1: fixed the setup-hash file list, which named stay1_run.py; the first queued run exited before any simulation)
