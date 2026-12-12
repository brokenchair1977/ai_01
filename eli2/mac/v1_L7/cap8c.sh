#!/bin/bash
# Mac cap test 3 (12-11): confirm L7 SUPK256 vs none on FRESH worlds 5003-5006, MX8 P24, 80k eps (vocab to ~300 words).
cd /Users/brian/ELI2_MACHINE/v1_003; export PYTHONPATH=/Users/brian/ELI2_MACHINE/ai_01_push/eli2/stay0c:/Users/brian/ELI2_MACHINE/ai_01_push/eli2
for w in 5003 5004 5005 5006; do for k in 0 256; do
  START=1.0 UPK=1024 POOL=24 SUPK=$k MX=8 MAXE=80000 LOG_E=4000 /Users/brian/ELI_Mac/.venv/bin/python -u eli_v1_live.py lives/cap8c_supk${k}_w$w $w > lives_cap8c_supk${k}_w$w.out 2>&1 &
done; done; wait
