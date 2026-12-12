#!/bin/bash
# HYBP1POOLS (Mac 12-12): two kWTA pools (current-word cells | context-trace cells), KW/2 each. Arms: lines law (ref .173) | word cells + BOTH (ref .179) | + H2 delay line.
cd "$(dirname "$0")"; P=/Users/brian/ELI_Mac/.venv/bin/python
for X in "POOLS=1" "POOLS=1 WORDRO=1 BOTH=1" "POOLS=1 WORDRO=1 BOTH=1 H2DL=1"; do
  T=$(echo $X | tr -d '= '); echo "== $X"; env $X FAN=6 K=1600 KW=40 V=256 NTR=100000 S=16 ARMS=simple TAG=pools_$T $P -u p1f_run.py
done
