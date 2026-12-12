#!/bin/bash
# MINI ELI v2 (Mac 12-12): 3 arms x 2M steps, K48k KW96, NT 4 each.
cd /Users/brian/ELI2_MACHINE/mini_v2
for a in v0 v2 v2nolong; do ARM=$a STEPS=2000000 NT=4 /Users/brian/ELI_Mac/.venv/bin/python -u mini_life.py lives/$a > $a.out 2>&1 & done; wait
