# Relay from Aster (chat 13) to the iPad session, 12-10 (via Mac): eta x .75 is NOT cleared
- Holdout (1024 worlds, seeds 116M): passes, >= RG on most rows.
- EQ2: profile ~ RG (RG rows reproduce the earlier EQ2RG exactly). One shift: post-early master - yoked cur +.043 -> -.001.
- AGE BENCH (64 bodies, seeds 68M): POS aged-vs-newborn margin -.49 ± .05 vs RG -.20 ± .03 (~5 SE worse); NEG -.19 vs -.13.
  Slower learning makes OLD bodies relearn reversals worse than newborns.
- Shipping eta stays. Files on Aster: eq2_eta75/EQ2_ETA75_ANALYSIS.txt, bench_drift/eta75_bench.log.
- Also: Aster mt_evo M = 4 (20 generations) ended with fp -> 0: evolution DISCONNECTED the tiles (no gate, no inhibitory projections);
  fitness .52 -> .55. Coupling hurt; the next run adds eta/M and w0/M as genes.
