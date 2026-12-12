#!/bin/bash
# HYBP1PD (Mac 12-12): pure current-word pool + word-cell graded delta (should approach the bigram table if the law can count). After HYBP1TRN.
cd "$(dirname "$0")"; P=/Users/brian/ELI_Mac/.venv/bin/python
while pgrep -f 'p1trn[.]sh' >/dev/null; do sleep 20; done
for X in "POOLS=1 WORDRO=1 DELTA=1" "POOLS=1 WORDRO=1 DELTA=1 TRN=1"; do
  T=$(echo $X | tr -d '= '); echo "== $X"; env $X FAN=6 K=1600 KW=40 V=256 NTR=100000 S=16 ARMS=simple TAG=pd_$T $P -u p1f_run.py
done
