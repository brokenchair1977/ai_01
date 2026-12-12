#!/bin/bash
# MINI ELI round 2 ARMS (chat 14, 12-12): 7 arms x 1M steps in 2 waves (24 GB RAM: each word-cell matrix is 1.7 GB).
# Starts after the HW ELI #2 rerun ends (it runs alone). Then the brain-evolution ladder (run_ladder.sh).
cd /Users/brian/ELI2_MACHINE/mini_v2
until grep -qs "quarter 4\|SAFETY" ../hw/hw_eli2.out || ! pgrep -f "hw_eli2[.]py" >/dev/null; do sleep 60; done
P=/Users/brian/ELI_Mac/.venv/bin/python
r() { n=$1; shift; env STEPS=1000000 "$@" $P -u mini_life.py lives2/$n > lives2/$n.out 2>&1 & }
r v2_lessonsonly NT=3 ARM=v2 PEVERY=1; r v2_gain4 NT=3 ARM=v2 GAIN=4; r v2_gain16 NT=3 ARM=v2 GAIN=16; r v2mix NT=3 ARM=v2mix; wait
r v2_slow NT=4 ARM=v2 SLOW=1; r v2_slowsleep NT=4 ARM=v2 SLOW=1 SLEEP=20000; r v2mix_all NT=4 ARM=v2mix GAIN=4 SLOW=1 SLEEP=20000; wait
[ -x run_ladder.sh ] && ./run_ladder.sh
