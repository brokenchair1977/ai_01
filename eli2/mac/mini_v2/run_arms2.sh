#!/bin/bash
# MINI ELI round 2 ARMS (chat 14, 12-12): 7 arms x 1M steps, NT 2 each. Starts after the HW ELI #2 rerun ends (it runs alone).
cd /Users/brian/ELI2_MACHINE/mini_v2
until grep -qs "quarter 4\|Traceback\|SAFETY" ../hw/hw_eli2.out; do sleep 60; done
P=/Users/brian/ELI_Mac/.venv/bin/python; E="STEPS=1000000 NT=2"
env $E ARM=v2 PEVERY=1            $P -u mini_life.py lives2/v2_lessonsonly > lives2/v2_lessonsonly.out 2>&1 &
env $E ARM=v2 GAIN=4              $P -u mini_life.py lives2/v2_gain4 > lives2/v2_gain4.out 2>&1 &
env $E ARM=v2 GAIN=16             $P -u mini_life.py lives2/v2_gain16 > lives2/v2_gain16.out 2>&1 &
env $E ARM=v2 SLOW=1              $P -u mini_life.py lives2/v2_slow > lives2/v2_slow.out 2>&1 &
env $E ARM=v2 SLOW=1 SLEEP=20000  $P -u mini_life.py lives2/v2_slowsleep > lives2/v2_slowsleep.out 2>&1 &
env $E ARM=v2mix                  $P -u mini_life.py lives2/v2mix > lives2/v2mix.out 2>&1 &
env $E ARM=v2mix GAIN=4 SLOW=1 SLEEP=20000 $P -u mini_life.py lives2/v2mix_all > lives2/v2mix_all.out 2>&1 &
wait
