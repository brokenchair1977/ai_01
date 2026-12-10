# MAC stop points, 12-09 ~22:35 PST (Brian: stop all, move to ELI2 new style). Bundle = ~/ELI_Mac/bundle/ELI_MAC_BUNDLE, PY = ~/ELI_Mac/.venv/bin/python
run | stopped gen | saved genome | resume command
MAC_T2E_plateau | 15 of 80 (killed; STOP file written; no val reached, CMA state lost) | runs/warm_T2E_pl.npy (start genome; gen0-15 not saved) | cd BUNDLE && OMP_NUM_THREADS=4 MB_WIDE=1 CELL_DEV=mps TEST=robust2t2e_mb GENES=DDMT2E IMPORT=thrum2e X0=runs/warm_T2E_pl.npy SIGMA=.15 SEED_OFF=1250000 PY evolve.py runs/MAC_T2E_plateau_r2 40 64
MAC_T2_from_R2wide_r2 (B) | 160 of 160 (finished) | runs/MAC_T2_from_R2wide_r2/law_mean.npy | done; diag/lesion/trace done
MAC_G_wide_rep_r2 (C) | 200 total (finished) | runs/MAC_G_wide_rep_r2/law_mean.npy | done; diag600 done
holdout v1 baselines | finished | runs/holdout_v1_*.json | frozen holdout.py sha256 14c4eb0a691b8a219e03cf214d200a3b5a421d75435328c00b77fc9887647d4a
queue ~/ELI2/sched/queue.txt | empty | - | scheduler idle (not killed; it is the shared runner)
