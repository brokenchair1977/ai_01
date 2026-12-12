#!/bin/bash
# MINI ELI round 2 CONTROLS (chat 14, 12-12): count-table oracles on the same stream + probes, 1M steps.
cd /Users/brian/ELI2_MACHINE/mini_v2
for a in bigram bag prefix; do ARM=$a STEPS=1000000 NT=1 /Users/brian/ELI_Mac/.venv/bin/python -u mini_life.py lives2/$a > lives2/$a.out 2>&1 & done; wait
