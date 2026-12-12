#!/bin/bash
# Mac cap test 2 (12-11): MX=8, POOL 24, L7 stable turnover SUPK {64, 256, 1024}, worlds 5000-5001, 40k eps.
cd /Users/brian/ELI2_MACHINE/v1_003; export PYTHONPATH=/Users/brian/ELI2_MACHINE/ai_01_push/eli2/stay0c:/Users/brian/ELI2_MACHINE/ai_01_push/eli2
for w in 5000 5001; do for k in 64 256 1024; do
  START=1.0 UPK=1024 POOL=24 SUPK=$k MX=8 MAXE=40000 LOG_E=2000 /Users/brian/ELI_Mac/.venv/bin/python -u eli_v1_live.py lives/cap8_supk${k}_w$w $w > lives_cap8_supk${k}_w$w.out 2>&1 &
done; done; wait
