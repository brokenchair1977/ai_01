#!/bin/bash
# HYBP1TRN (chat 14 12-12): normalised history trace (x(1-decay), past only) with/without POOLS; lines law and WORDRO+BOTH. After HYBP1POOLS.
cd "$(dirname "$0")"; P=/Users/brian/ELI_Mac/.venv/bin/python
while pgrep -f 'p1pools[.]sh' >/dev/null; do sleep 20; done
for X in "TRN=1" "TRN=1 POOLS=1" "TRN=1 WORDRO=1 BOTH=1" "TRN=1 POOLS=1 WORDRO=1 BOTH=1"; do
  T=$(echo $X | tr -d '= '); echo "== $X"; env $X FAN=6 K=1600 KW=40 V=256 NTR=100000 S=16 ARMS=simple TAG=trn_$T $P -u p1f_run.py
done
