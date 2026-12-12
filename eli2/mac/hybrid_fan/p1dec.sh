#!/bin/bash
# HYBP1DEC (chat 14 12-12): simple body V256 K1600 KW40 FAN6 S16. Arms: delay-line H2 | word-cell readout | both. Ref = fan_D0_F6_uni (.173).
cd "$(dirname "$0")"; P=/Users/brian/ELI_Mac/.venv/bin/python
while pgrep -f 'p1pc[.]sh' >/dev/null; do sleep 30; done
for X in "H2DL=1" "WORDRO=1" "H2DL=1 WORDRO=1"; do
  T=$(echo $X | tr -d '= '); echo "== $X"; env $X FAN=6 K=1600 KW=40 V=256 NTR=100000 S=16 ARMS=simple TAG=dec_$T $P -u p1f_run.py
done
