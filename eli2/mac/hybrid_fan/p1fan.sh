#!/bin/bash
# HYBP1FAN (chat 14 12-11): simple body V256 NTR100k S16 K1600 KW40; DELTA {0,1} x FAN {6,12,24} x CLAW {uni,half}.
cd "$(dirname "$0")"; P=/Users/brian/ELI_Mac/.venv/bin/python
for DL in 0 1; do for F in 6 12 24; do for C in uni half; do
  echo "== DELTA=$DL FAN=$F CLAW=$C"; DELTA=$DL FAN=$F CLAW=$C K=1600 KW=40 V=256 NTR=100000 S=16 ARMS=simple TAG=fan_D${DL}_F${F}_${C} $P -u p1f_run.py
done; done; done
